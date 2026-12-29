#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Contains the dynamic nested sampler class :class:`DynamicSampler` used to
dynamically allocate nested samples. Note that :class:`DynamicSampler`
implicitly wraps a :class:`~dynesty.sampler.Sampler`. Also contains
the weight function :meth:`weight_function` and stopping function
:meth:`stopping_function`. These are used by default within
:class:`DynamicSampler` if corresponding functions are not provided
by the user.

"""

import sys
import warnings
import math
import copy
from enum import Enum
import numpy as np
from .sampler import Sampler, _initialize_live_points
from .results import Results
from .utils import (get_seed_sequence, get_print_func, _kld_error,
                    compute_integrals, IteratorResult, IteratorResultShort,
                    RunRecord, get_neff_from_logwt, DelayTimer, save_sampler,
                    restore_sampler, _combine_logvol_inits)

__all__ = [
    "DynamicSampler",
    "weight_function",
    "stopping_function",
]


class DynamicSamplerStatesEnum(Enum):
    """ """
    INIT = 1  # after the constructor
    LIVEPOINTSINIT = 2  # after generating livepoints
    INBASE = 3  # during base runs
    BASE_DONE = 4  # base run done
    INBATCH = 5  # after at least one batch
    BATCH_DONE = 6  # after at least one batch
    INBASEADDLIVE = 7  # during addition of livepoints in the
    INBATCHADDLIVE = 8  # during addition of livepoints in the
    RUN_DONE = 9  # The run has ended


def compute_weights(results):
    """ Derive evidence and posterior weights.
    return two arrays, evidence weights and posterior weights
    """
    logl = results.logl
    logz = results.logz  # final ln(evidence)
    logvol = results.logvol
    logwt = results.logwt
    samples_n = results.samples_n

    if np.ptp(logz) == 0:
        # this pathological case can happen if all logl are very small
        # and all logz are very small and the same
        # then the calculation below fails
        warnings.warn('''The calculation of weights is seeing same
logz values associated with all the samples. It may mean somethings is
wrong with your likelihood.''')
        zweight = np.ones(len(logl)) / len(logl)
    else:
        # Var(ln Z) = sum_k Q_k^2/n_k^2 (see compute_integrals), so extra
        # live points reduce it most where Q_k/n_k is largest.
        # Q_k = 1 - B_k/Z with B_k = Z_k + (L_{k-1}+L_k)/2 * X_k
        # (Q_k < 0 only by O(X_N), the volume left after the last point)
        logb = np.logaddexp(
            logz,
            np.logaddexp(logl, np.r_[-np.inf, logl[:-1]]) + math.log(0.5) +
            logvol)
        zweight = np.maximum(-np.expm1(logb - logz[-1]), 0) / samples_n
        zweight /= np.sum(zweight)

    # Derive posterior weights.
    pweight = np.exp(logwt - logz[-1])  # importance weight
    pweight /= np.sum(pweight)  # normalize
    return zweight, pweight


def weight_function(results, args=None, return_weights=False):
    """
    The default weight function utilized by :class:`DynamicSampler`.
    Zipped parameters are passed to the function via :data:`args`.
    Assigns each point a weight based on a weighted average of the
    posterior and evidence information content::

        weight = pfrac * pweight + (1. - pfrac) * zweight

    where `pfrac` is the fractional importance placed on the posterior,
    the evidence weight `zweight` is the sensitivity of ln(Z) to the
    prior volume shrinkage at that point divided by the number of live
    points (where extra live points reduce the ln(Z) uncertainty the most),
    and the posterior weight `pweight` is the sample's importance weight.

    Returns a set of log-likelihood bounds set by the earliest/latest
    samples where `weight > maxfrac * max(weight)`, with additional
    left/right padding based on `pad`.

    Parameters
    ----------
    results : :class:`Results` instance
        :class:`Results` instance.

    args : dictionary of keyword arguments, optional
        Arguments used to set the log-likelihood bounds used for sampling,
        as described above. Default values are `pfrac = 0.8`, `maxfrac = 0.8`,
        and `pad = 1`.

    return_weights : bool, optional
        Whether to return the individual weights (and their components) used
        to compute the log-likelihood bounds. Default is `False`.

    Returns
    -------
    logl_bounds : tuple with shape (2,)
        Log-likelihood bounds `(logl_min, logl_max)` determined by the weights.

    weights : tuple with shape (3,), optional
        The individual weights `(pweight, zweight, weight)` used to determine
        `logl_bounds`.

    """

    # Initialize hyperparameters.
    if args is None:
        args = {}
    pfrac = args.get('pfrac', 0.8)
    if not 0. <= pfrac <= 1.:
        raise ValueError(
            f"The provided `pfrac` {pfrac} is not between 0. and 1.")
    maxfrac = args.get('maxfrac', 0.8)
    if not 0. <= maxfrac <= 1.:
        raise ValueError(
            f"The provided `maxfrac` {maxfrac} is not between 0. and 1.")
    lpad = args.get('pad', 1)
    if lpad < 0:
        raise ValueError(f"`lpad` {lpad} is less than zero.")

    zweight, pweight = compute_weights(results)

    # Compute combined weights.
    weight = (1. - pfrac) * zweight + pfrac * pweight

    # Compute logl bounds
    # we pad by lpad on each side (2lpad total)
    # if this brings us outside the range on on side, I add it on another
    nsamps = len(weight)
    bounds = np.nonzero(weight > maxfrac * np.max(weight))[0]
    bounds = (bounds[0] - lpad, bounds[-1] + lpad)
    logl = results.logl
    if bounds[1] > nsamps - 1:
        # overflow on the RHS, so we move the left side
        bounds = [bounds[0] - (bounds[1] - (nsamps - 1)), nsamps - 1]
    if bounds[0] <= 0:
        # if we overflow on the left side we set the edge to -inf and expand
        # the RHS
        logl_min = -np.inf
        logl_max = logl[min(bounds[1] - bounds[0], nsamps - 1)]
    else:
        logl_min, logl_max = logl[bounds[0]], logl[bounds[1]]

    if bounds[1] == nsamps - 1:
        logl_max = np.inf
    if return_weights:
        return (logl_min, logl_max), (pweight, zweight, weight)

    return (logl_min, logl_max)


def stopping_function(results,
                      args=None,
                      rstate=None,
                      mapper=None,
                      return_vals=False):
    """
    The default stopping function utilized by :class:`DynamicSampler`.
    Zipped parameters are passed to the function via :data:`args`.
    Assigns the run a stopping value based on a weighted average of the
    stopping values for the posterior and evidence::

        stop = pfrac * stop_post + (1.- pfrac) * stop_evid

    The evidence stopping value is based on the estimated evidence error
    (i.e. standard deviation) relative to a given threshold::

        stop_evid = evid_std / evid_thresh

    The posterior stopping value is based on the estimated effective number
    of samples.

        stop_post = target_n_effective / n_effective

    Estimates of the mean and standard deviation are computed using `n_mc`
    realizations of the input using a provided `'error'` keyword (either
    `'jitter'` or `'resample'`, which call related functions
    :func:`~dynesty.utils.jitter_run` and :func:`~dynesty.utils.resample_run`,
    respectively.

    Returns the boolean `stop <= 1`. If `True`, the :class:`DynamicSampler`
    will stop adding new samples to our results.

    Parameters
    ----------
    results : :class:`Results` instance
        :class:`Results` instance.

    args : dictionary of keyword arguments, optional
        Arguments used to set the stopping values. Default values are
        `pfrac = 1.0`, `evid_thresh = 0.1`,
        `target_n_effective = max(10000, ndim^2)`, `n_mc = 0`,
        `error = 'jitter'`, and `approx = True`.

    rstate : `~numpy.random.Generator`, optional
        `~numpy.random.Generator` instance.

    mapper : `map` function, optional
        An alias to a `map`-like function. This allows users to pass
        functions from pools (e.g., `pool.map`) to compute realizations in
        parallel. By default the standard `map` function is used.

    return_vals : bool, optional
        Whether to return the stopping value (and its components). Default
        is `False`.

    Returns
    -------
    stop_flag : bool
        Boolean flag indicating whether we have passed the desired stopping
        criteria.

    stop_vals : tuple of shape (3,), optional
        The individual stopping values `(stop_post, stop_evid, stop)` used
        to determine the stopping criteria.

    """

    # Initialize values.
    if args is None:
        args = {}
    if mapper is None:
        mapper = map

    # Initialize hyperparameters.
    pfrac = args.get('pfrac', 1.0)
    if not 0. <= pfrac <= 1.:
        raise ValueError(
            f"The provided `pfrac` {pfrac} is not between 0. and 1.")
    evid_thresh = args.get('evid_thresh', 0.1)
    if pfrac < 1. and evid_thresh < 0.:
        raise ValueError(
            f"The provided `evid_thresh` {evid_thresh} is not non-negative "
            f"even though `pfrac` is {pfrac}.")
    target_n_effective = args.get('target_n_effective')
    if target_n_effective is None:
        # The reason to scale with square of number of
        # dimensions is because the number coefficients
        # defining covariance is roughly 0.5 * N^2
        ndim = results.samples_u.shape[1]
        target_n_effective = max(ndim * ndim, 10000)

    if pfrac > 0. and target_n_effective < 0.:
        raise ValueError(
            f"The provided `target_n_effective` {target_n_effective} " +
            f"is not non-negative even though `pfrac` is {pfrac}")
    n_mc = args.get('n_mc', 0)
    if n_mc < 0:
        raise ValueError(f"The number of realizations {n_mc} must be greater "
                         "or equal to zero.")
    if n_mc > 0 and n_mc < 20:
        warnings.warn("Using a small number of realizations might result in "
                      "excessively noisy stopping value estimates.")
    error = args.get('error', 'jitter')
    if error not in {'jitter', 'resample'}:
        raise ValueError(f"The chosen `'error'` option {error} is not valid.")
    approx = args.get('approx', True)

    if n_mc > 1:
        # Compute realizations of ln(evidence) and the KL divergence.
        rlist = [results for i in range(n_mc)]
        error_list = [error for i in range(n_mc)]
        approx_list = [approx for i in range(n_mc)]
        seeds = get_seed_sequence(rstate, n_mc)
        args = zip(rlist, error_list, approx_list, seeds)
        outputs = list(mapper(_kld_error, args))
        lnz_arr = np.array([res[1].logz[-1] for res in outputs])
        # Evidence stopping value.
        lnz_std = np.std(lnz_arr)
    else:
        lnz_std = results.logzerr[-1]

    stop_evid = lnz_std / evid_thresh

    n_effective = get_neff_from_logwt(results.logwt)
    stop_post = target_n_effective / n_effective

    # Effective stopping value.
    stop = pfrac * stop_post + (1. - pfrac) * stop_evid

    if return_vals:
        return stop <= 1., (stop_post, stop_evid, stop)
    else:
        return stop <= 1.


def _configure_batch_sampler(main_sampler,
                             nlive_new,
                             update_interval,
                             logl_bounds=None,
                             save_bounds=None):
    """
    This is a utility method that construct a new internal
    sampler that will sample one batch.
    Since the setting up requires us coming up with a set of
    of starting live points we also prepare the first list points
    that will be yielded by the "master" sampler (but those are
    yielded just for printing).

    This method should not modify the parent sampler at all other
    than using the parent's random number generator

    Parameters
    ----------
    main_sampler: DynamicNestedSampler
        The parent sampler that we'll use to initialize a new sampler

    nlive_new: integer
        The number of live-points in the new sampler

    update_interval : int
        Only update the bounding distribution
        every `update_interval`-th likelihood call. Note that
        here it must be integer

    logl_bounds: tuple
        Tuple of bounds in loglikelihood for the batch

    save_bounds: bool
        If true bounds will be preserved

    Returns
    -------
    batch_sampler: Sampler
        The sampler that will actually execute the batch.
        It will also have a first_points attribute with the list
        of IteratorResultShorts
    ncall: integer
        Number of likelihood calls throughout
    niter: integer
        Number of iterations
    logl_min: float
        actually used logl_min as we may modify logl_bound
    logl_max: float
        actually used logl_max
    """

    # Things to consider in this method
    # Because we are not yielding samples from this method directly, we
    # are not expecting that the .save() will save a state
    # before or in the middle of running this method

    # Counters of calls and iterations throughout.
    ncall = 0
    niter = 0

    # Grab results from saved run.
    saved_u = np.array(main_sampler.saved_run['u'])
    saved_v = np.array(main_sampler.saved_run['v'])
    saved_logl = np.array(main_sampler.saved_run['logl'])
    saved_logvol = np.array(main_sampler.saved_run['logvol'])
    saved_scale = np.array(main_sampler.saved_run['scale'])
    saved_blobs = np.array(main_sampler.saved_run['blob'])
    # saved_proposal_stats = np.array(main_sampler.saved_run['proposal_stats'])
    # this is not really used
    first_points = []

    # This will be a list of first points yielded from
    # this batch before we start proper sampling
    batch_sampler = Sampler(
        main_sampler.loglikelihood,
        main_sampler.prior_transform,
        main_sampler.ndim,
        main_sampler.live_init,  # this is not used at all
        # as we replace the starting points
        main_sampler.sampling,
        main_sampler.bounding,
        bound_update_interval=update_interval,
        first_bound_update=main_sampler.first_bound_update,
        rstate=main_sampler.rstate,
        queue_size=main_sampler.queue_size,
        pool=main_sampler.pool,
        use_pool=main_sampler.use_pool,
        ncdim=main_sampler.ncdim,
        blob=main_sampler.blob,
        bound_bootstrap=main_sampler.bound_bootstrap,
        bound_enlarge=main_sampler.bound_enlarge)
    batch_sampler.save_bounds = save_bounds
    batch_sampler.logl_first_update = main_sampler.sampler.logl_first_update

    # Initialize ln(likelihood) bounds.
    if logl_bounds is None:
        # the reason we set logl_max to not the highest logl
        # is because the last few points are always added in the end
        # without sampling through add_live_points()
        # so here I pick up the first point where the volume is
        # Vmin*nlive where Vmin is the smallest volume previously seen.
        logl_max_pos = np.nonzero(saved_logvol < (saved_logvol[-1] +
                                                  np.log(nlive_new)))[0]
        if len(logl_max_pos) > 0:
            logl_max_pos = logl_max_pos[-1]
        else:
            logl_max_pos = len(saved_logl) - 1
        logl_min, logl_max = -np.inf, saved_logl[logl_max_pos]
    else:
        logl_min, logl_max = logl_bounds
    # IMPORTANT we update these in the process

    # Check whether the lower bound encompasses all previous saved
    # samples.
    psel = np.all(saved_logl > logl_min)
    if psel:
        # If the lower bound encompasses all saved samples, we want
        # to propose a new set of points from the unit cube.
        (live_u, live_v, live_logl,
         live_blobs), logvol0, init_ncalls = _initialize_live_points(
             None,
             main_sampler.prior_transform,
             main_sampler.loglikelihood,
             main_sampler.mapper,
             nlive=nlive_new,
             ndim=main_sampler.ndim,
             rstate=main_sampler.rstate,
             blob=main_sampler.blob,
             use_pool_ptform=main_sampler.use_pool_ptform,
             use_pool_logl=main_sampler.use_pool_logl)
        live_bound = np.zeros(nlive_new, dtype=int)
        live_it = np.zeros(nlive_new, dtype=int)
        live_nc = np.ones(nlive_new, dtype=int)
        # we should have evaluated the function once per point
        live_proposal_stats = None

        ncall += init_ncalls
        # Return live points in generator format.
        for i in range(nlive_new):
            # TODO is the self.eff the right efficiency to use here
            # check worst_it
            first_points.append(
                IteratorResultShort(worst=-i - 1,
                                    ustar=live_u[i],
                                    vstar=live_v[i],
                                    loglstar=live_logl[i],
                                    nc=1,
                                    worst_it=live_it[i] + main_sampler.it,
                                    boundidx=0,
                                    bounditer=0,
                                    eff=main_sampler.eff,
                                    delta_logz=np.nan,
                                    proposal_stats=None))
        batch_sampler.update_bound_if_needed(logl_min)
        # Trigger an update of the internal bounding distribution based
        # on the "new" set of live points.
        # That should force the switch from UnitCube bound to
        # Proper bound
    else:
        # If the lower bound doesn't encompass all base samples,
        # we need to create a uniform sample from the prior subject
        # to the likelihood boundary constraint

        subset0 = np.nonzero(saved_logl > logl_min)[0]

        if len(subset0) == 0:
            raise RuntimeError('Could not find live points in the '
                               'required logl interval. Please report!\n'
                               f'Diagnostics. logl_min: {logl_min} '
                               f'logl_bounds: {logl_bounds} '
                               f'saved_loglmax: {saved_logl.max()}')

        # Also if we don't have enough live points above the boundary
        # we simply go down to collect our nlive_new points
        if len(subset0) < nlive_new:
            if len(saved_logl) < nlive_new:
                # It means we don't even have nlive_new points
                # in our base runs so we just take everything
                subset0 = np.arange(len(saved_logl))
            else:
                # otherwise we just move the boundary down
                # to collect our nlive_new points
                subset0 = np.arange(subset0[-1] - nlive_new + 1,
                                    subset0[-1] + 1)
            # IMPORTANT We have to update the lower bound for sampling
            # otherwise some of our live points do not satisfy it

            # we want our points to be strictly above the logl_min
            if subset0[0] > 0:
                logl_min = saved_logl[subset0[0] - 1]
            else:
                logl_min = -np.inf

        live_scale = saved_scale[subset0[0]]
        # set the scale based on the lowest point

        # we are weighting each point by X_i to ensure
        # uniformyish sampling within boundary volume
        # It doesn't have to be super uniform as we'll sample
        # again, but still
        cur_log_uniwt = saved_logvol[subset0]
        cur_uniwt = np.exp(cur_log_uniwt - cur_log_uniwt.max())
        cur_uniwt = cur_uniwt / cur_uniwt.sum()
        # I normalize in linear space rather then using logsumexp
        # because cur_uniwt.sum() needs to be 1 for random.choice

        # we are now randomly sampling with weights
        # notice that since we are sampling without
        # replacement we aren't guaranteed to be able
        # to get nlive_new points
        # so we get min(nlive_new,subset.sum())
        # in that case the sample technically won't be
        # uniform
        n_pos_weight = (cur_uniwt > 0).sum()

        subset = main_sampler.rstate.choice(subset0,
                                            size=min(nlive_new, n_pos_weight),
                                            p=cur_uniwt,
                                            replace=False)
        # subset will now have indices of selected points from
        # saved_* arrays
        cur_nlive = len(subset)
        if cur_nlive == 1:
            raise RuntimeError('Only one live point is selected\n' +
                               'Please report the error on github!' +
                               f'Diagnostics nlive_new: {nlive_new} ' +
                               f'cur_nlive: {cur_nlive}' +
                               f'n_pos_weight: {n_pos_weight}' +
                               f'cur_wt: {cur_uniwt}')
        # We are doing copies here, because live_* stuff is
        # updated in place
        live_u = saved_u[subset, :].copy()
        live_v = saved_v[subset, :].copy()
        live_logl = saved_logl[subset].copy()
        live_blobs = saved_blobs[subset].copy()

        # Hack the internal sampler by overwriting the live points
        # and scale factor.
        batch_sampler.nlive = cur_nlive
        batch_sampler.live_u = live_u
        batch_sampler.live_v = live_v
        batch_sampler.live_logl = live_logl
        # the scale is set for the sampler that will be used after
        # the switch from the unit cube sampling
        batch_sampler.internal_sampler_next.scale = live_scale
        batch_sampler.live_blobs = live_blobs
        batch_sampler.live_proposal_stats = [None] * cur_nlive
        batch_sampler.update_bound_if_needed(logl_min)
        # Trigger an update of the internal bounding distribution based
        # on the "new" set of live points.

        live_u = np.empty((nlive_new, main_sampler.ndim))
        live_v = np.empty((nlive_new, saved_v.shape[1]))
        live_logl = np.empty(nlive_new)
        # the new live points are drawn from the bound just constructed
        live_bound = np.full(nlive_new, batch_sampler.nbound - 1, dtype=int)
        live_it = np.zeros(nlive_new, dtype=int)

        live_nc = np.empty(nlive_new, dtype=int)
        if main_sampler.blob:
            live_blobs = []
        else:
            live_blobs = None
        live_proposal_stats = [None] * nlive_new

        # Sample a new batch of `nlive_new` live points using the
        # internal sampler given the `logl_min` constraint.
        for i in range(nlive_new):
            newpt = batch_sampler._new_point(logl_min)
            (live_u[i], live_v[i], live_logl[i], live_nc[i],
             live_proposal_stats[i]) = newpt
            if main_sampler.blob:
                blob = newpt[2].blob
                live_blobs.append(blob)
            else:
                blob = None

            ncall += live_nc[i]

            # Return live points in generator format.
            # these won't be saved but just used for printing
            first_points.append(
                IteratorResultShort(worst=-i - 1,
                                    ustar=live_u[i],
                                    vstar=live_v[i],
                                    loglstar=live_logl[i],
                                    nc=live_nc[i],
                                    worst_it=live_it[i] + main_sampler.it,
                                    boundidx=live_bound[i],
                                    bounditer=live_bound[i],
                                    eff=main_sampler.eff,
                                    delta_logz=np.nan,
                                    proposal_stats=live_proposal_stats[i]))
    niter += nlive_new
    # Overwrite the previous set of live points in our internal sampler
    # with the new batch of points we just generated.
    batch_sampler.nlive = nlive_new

    # All the arrays are newly created in this function
    # We don't need to worry about them being parts of other arrays
    batch_sampler.live_u = live_u
    batch_sampler.live_v = live_v
    batch_sampler.live_logl = live_logl
    batch_sampler.live_bound = live_bound
    batch_sampler.live_blobs = live_blobs
    batch_sampler.live_it = live_it
    batch_sampler.live_proposal_stats = live_proposal_stats

    if psel:
        batch_sampler.logvol_init = logvol0

    # Figure out where the new run would would join the previous run
    if logl_min == -np.inf:
        vol_idx = 0
    else:
        vol_idx = np.argmin(np.abs(saved_logl - logl_min)) + 1

    # truncate information in the saver of the internal sampler
    # to make it look like we are just continuing
    for k in batch_sampler.saved_run.keys():
        batch_sampler.saved_run[k] = main_sampler.saved_run[k][:vol_idx]

    batch_sampler.dlv = math.log((nlive_new + 1.) / nlive_new)

    batch_sampler.first_points = first_points
    # We save these points in the object to ensure we can
    # resume from an interrupted run
    return batch_sampler, ncall, niter, logl_min, logl_max


class DynamicSampler:
    """
    A dynamic nested sampler that allocates live points adaptively during
    a single run according to a specified weight function until a specified
    stopping criteria is reached.

    Parameters
    ----------
    loglikelihood : function
        Function returning ln(likelihood) given parameters as a 1-d `~numpy`
        array of length `ndim`.

    prior_transform : function
        Function transforming a sample from the a unit cube to the parameter
        space of interest according to the prior.

    ndim : int
        Number of parameters accepted by `prior_transform`.

    sampling : :class:`~dynesty.internal_samplers.InternalSampler` instance
        The sampler used to propose new live points within the likelihood
        constraint, conditioned on the provided bounds.

    bounding : str or :class:`~dynesty.bounding.Bound` instance
        The bounding distribution (`'none'`, `'single'`, `'multi'`,
        `'balls'`, `'cubes'` or a `Bound` instance).

    nlive0 : int, optional
        Default number of live points to use

    ncdim : int, optional
        Number of clustered dimensions

    rstate : `~numpy.random.Generator`, optional
        `~numpy.random.Generator` instance.

    pool : pool, optional
        Use this pool of workers to execute operations in parallel.

    use_pool : dict
        A dictionary containing flags indicating where the provided `pool`
        should be used to execute operations in parallel.

    queue_size : int, optional
        Carry out likelihood evaluations in parallel by queueing up new live
        point proposals using (at most) this many threads/members.

    bound_update_interval_ratio : float, optional
        Update the bounding distribution every
        `bound_update_interval_ratio * nlive` likelihood calls.

    first_bound_update : dict, optional
        A dictionary containing parameters governing when the sampler should
        first update the bounding distribution from the unit cube to the one
        specified by `bounding` (`'min_ncall'` and `'min_eff'`).

    bound_bootstrap : int, optional
        The number of bootstrapped realizations used to enlarge the bounds.

    bound_enlarge : float, optional
        The factor by which the volume of the bounds is enlarged.

    blob : bool, optional
        Whether the log-likelihood returns a blob in addition to the logl.

    cite : str, optional
        The citation information for the run.
    """

    def __init__(self,
                 loglikelihood,
                 prior_transform,
                 ndim,
                 sampling,
                 bounding,
                 nlive0=None,
                 ncdim=None,
                 rstate=None,
                 pool=None,
                 use_pool=None,
                 queue_size=None,
                 bound_update_interval_ratio=None,
                 first_bound_update=None,
                 bound_bootstrap=None,
                 bound_enlarge=None,
                 blob=None,
                 cite=None):

        # distributions
        self.loglikelihood = loglikelihood
        self.prior_transform = prior_transform
        self.ndim = ndim
        self.ncdim = ncdim
        self.blob = blob or False
        # bounding/sampling
        self.bounding = bounding
        self.sampling = sampling
        self.bound_update_interval_ratio = bound_update_interval_ratio
        self.first_bound_update = first_bound_update

        # internal sampler object
        self.sampler = None

        self.bound_enlarge, self.bound_bootstrap = (bound_enlarge,
                                                    bound_bootstrap)

        # TODO FIX
        self.cite = cite

        # random state
        self.rstate = rstate

        # parallelism
        self.queue_size = queue_size
        self.pool = pool
        if self.pool is None:
            self.mapper = map
        else:
            self.mapper = pool.map

        self.use_pool = use_pool  # provided flags for when to use the pool
        self.use_pool_ptform = use_pool.get('prior_transform', True)
        self.use_pool_logl = use_pool.get('loglikelihood', True)
        self.use_pool_evolve = use_pool.get('propose_point', True)
        self.use_pool_update = use_pool.get('update_bound', True)
        self.use_pool_stopfn = use_pool.get('stop_function', True)

        # sampling details
        self.it = 1  # number of iterations
        self.batch = 0  # number of batches allocated dynamically
        self.ncall = 0  # number of function calls
        self.bound_list = []  # initial states used to compute bounds
        # whether the bounds of the base run and of all the batches
        # were saved
        self.save_bounds = True
        self.eff = 1.  # sampling efficiency
        self.nlive0 = nlive0
        self.internal_state = DynamicSamplerStatesEnum.INIT

        self.saved_run = RunRecord(dynamic=True)
        self.base_run = RunRecord(dynamic=True)
        self.new_run = None

        self.new_logl_min, self.new_logl_max = -np.inf, np.inf
        # logl bounds of latest "new" run

        self.logvol_init = 0.
        # initial log-volume estimate of the combined run; updated
        # in combine_runs() when a prior-sampled batch is merged in
        self.new_logvol_init = 0.
        # initial log-volume estimate of the latest "new" run

        # these are set-up during sampling
        self.live_u = None
        self.live_v = None
        self.live_it = None
        self.live_bound = None
        self.live_logl = None
        self.live_init = None
        self.nlive_init = None
        self.batch_sampler = None
        self.checkpoint_timer = None
        # the reason why we need a global object is to
        # preserve the timer between batch calls
        self.live_blobs = None

        self.cite = cite

    def __setstate__(self, state):
        self.__dict__ = state
        # these are missing in the files saved by older versions
        for run in [self.saved_run, self.new_run]:
            if run is not None and 'batch_proposal_stats' not in run.keys():
                run['batch_proposal_stats'] = []
        self.pool = None
        self.mapper = map

    def __getstate__(self):
        """Get state information for pickling."""

        state = self.__dict__.copy()

        # deal with pool
        del state['pool']  # remove pool
        del state['mapper']  # remove `pool.map` function hook

        return state

    def save(self, fname):
        """
        Save the state of the dynamic sampler in a file

        Parameters
        ----------
        fname : string
            Filename of the save file.

        """
        save_sampler(self, fname)

    @staticmethod
    def restore(fname, pool=None):
        """
        Restore the dynamic sampler from a file.
        It is assumed that the file was created using .save() method
        of DynamicNestedSampler or as a result of checkpointing during
        run_nested()

        Parameters
        ----------
        fname : string
            Filename of the save file.
        pool : object(optional)
            The multiprocessing pool-like object that supports map()
            calls that will be used in the restored object.

        """
        return restore_sampler(fname, pool=pool)

    def __get_update_interval(self, update_interval, nlive):
        if update_interval is None:
            cur_update_interval_ratio = self.bound_update_interval_ratio
        elif isinstance(update_interval, int):
            cur_update_interval_ratio = update_interval / nlive
        elif isinstance(update_interval, float):
            cur_update_interval_ratio = update_interval
        else:
            raise RuntimeError(
                str.format('Weird update_interval value {}', update_interval))
        update_interval = int(
            max(min(np.round(cur_update_interval_ratio * nlive), sys.maxsize),
                1))
        return update_interval

    def reset(self):
        """Re-initialize the sampler."""

        # sampling
        DynamicSampler.__init__(
            self,
            self.loglikelihood,
            self.prior_transform,
            self.ndim,
            self.sampling,
            self.bounding,
            nlive0=self.nlive0,
            ncdim=self.ncdim,
            rstate=self.rstate,
            pool=self.pool,
            use_pool=self.use_pool,
            queue_size=self.queue_size,
            bound_update_interval_ratio=self.bound_update_interval_ratio,
            first_bound_update=self.first_bound_update,
            bound_bootstrap=self.bound_bootstrap,
            bound_enlarge=self.bound_enlarge,
            blob=self.blob,
            cite=self.cite)

    @property
    def results(self):
        """Saved results from the dynamic nested sampling run. All saved
        bounds are also returned."""
        d = {}
        for k in [
                'nc', 'v', 'id', 'batch', 'it', 'u', 'n', 'logwt', 'logl',
                'logvol', 'logz', 'h', 'batch_nlive', 'batch_logl_bounds',
                'blob', 'proposal_stats'
        ]:
            d[k] = np.array(self.saved_run[k])
        # saved_run has no running ln(Z) variance, it is computed here
        logzvar = compute_integrals(logl=d['logl'],
                                    logvol=d['logvol'],
                                    logvol_init=self.logvol_init)[2]

        # Add all saved samples (and ancillary quantities) to the results.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = [('niter', self.it - 1), ('ncall', d['nc']),
                       ('eff', self.eff), ('samples', d['v']),
                       ('logvol_init', self.logvol_init)]
            for k in ['id', 'batch', 'it', 'u', 'n']:
                results.append(('samples_' + k, d[k]))
            for k in [
                    'logwt', 'logl', 'logvol', 'logz', 'batch_nlive',
                    'batch_logl_bounds', 'blob', 'proposal_stats'
            ]:
                results.append((k, d[k]))
            results.append(('logzerr', np.sqrt(logzvar)))
            results.append(('information', d['h']))
        results.append(('scale', np.array(self.saved_run['scale'])))
        results.append(('batch_proposal_stats',
                        list(self.saved_run['batch_proposal_stats'])))

        # Add any saved bounds (and ancillary quantities) to the results.
        if self.save_bounds:
            results.append(('bound', copy.deepcopy(self.bound_list)))
            results.append(
                ('bound_iter', np.array(self.saved_run['bounditer'])))
            results.append(
                ('samples_bound', np.array(self.saved_run['boundidx'])))

        return Results(results)

    @property
    def n_effective(self):
        """
        Estimate the effective number of posterior samples using the Kish
        Effective Sample Size (ESS) where `ESS = sum(wts)^2 / sum(wts^2)`.
        Note that this is `len(wts)` when `wts` are uniform and
        `1` if there is only one non-zero element in `wts`.

        """
        logwt = self.saved_run['logwt']
        if len(logwt) == 0 or np.isneginf(np.max(logwt)):
            # If there are no saved weights, or its -inf return 0.
            return 0
        else:
            return get_neff_from_logwt(np.asarray(logwt))

    @property
    def citations(self):
        """
        Return list of papers that should be cited given the specified
        configuration of the sampler.

        """

        return self.cite

    def sample_initial(self,
                       nlive=None,
                       update_interval=None,
                       first_update=None,
                       maxiter=None,
                       maxcall=None,
                       logl_max=np.inf,
                       dlogz=0.01,
                       live_points=None,
                       save_bounds=True,
                       resume=False):
        """
        Generate a series of initial samples from a nested sampling
        run using a fixed number of live points using an internal
        :class:`~dynesty.sampler.Sampler`. Instantiates a
        generator that will be called by the user.

        Parameters
        ----------
        nlive : int, optional
            The number of live points to use for the baseline nested
            sampling run. Default is the number of live points given at
            initialization (`nlive0`).

        update_interval : int or float, optional
            If an integer is passed, only update the bounding distribution
            every `update_interval`-th likelihood call. If a float is passed,
            update the bound after every `round(update_interval * nlive)`-th
            likelihood call. Larger update intervals can be more efficient
            when the likelihood function is quick to evaluate. If no value is
            provided, defaults to the value passed during initialization.

        first_update : dict, optional
            A dictionary containing parameters governing when the sampler will
            first update the bounding distribution from the unit cube
            (`'none'`) to the one specified by `bound`. If not provided,
            defaults to the value passed during initialization.

        maxiter : int, optional
            Maximum number of iterations. Iteration may stop earlier if the
            termination condition is reached. Default is `sys.maxsize`
            (no limit).

        maxcall : int, optional
            Maximum number of likelihood evaluations. Iteration may stop
            earlier if termination condition is reached. Default is
            `sys.maxsize` (no limit).

        dlogz : float, optional
            Iteration will stop when the estimated contribution of the
            remaining prior volume to the total evidence falls below
            this threshold. Explicitly, the stopping criterion is
            `ln(z + z_est) - ln(z) < dlogz`, where `z` is the current
            evidence from all saved samples and `z_est` is the estimated
            contribution from the remaining volume. The default is
            `0.01`.

        logl_max : float, optional
            Iteration will stop when the sampled ln(likelihood) exceeds the
            threshold set by `logl_max`. Default is no bound (`np.inf`).

        live_points : list of 3 `~numpy.ndarray` each with shape (nlive, ndim)
            and optionally list of blobs associated with these likelihood calls
            (if blob=True in the sampler)
            A set of live points used to initialize the nested sampling run.
            Contains `live_u`, the coordinates on the unit cube, `live_v`, the
            transformed variables, and `live_logl`, the associated
            loglikelihoods. By default, if these are not provided the initial
            set of live points will be drawn from the unit `ndim`-cube.
            **WARNING: It is crucial that the initial set of live points have
            been sampled from the prior. Failure to provide a set of valid
            live points will lead to incorrect results.**

        save_bounds : bool, optional
            Whether or not to save past distributions used to bound
            the live points internally. Default is `True`.

        resume : bool, optional
            If `True`, continue a previously interrupted run (e.g. one
            restored from a checkpoint file) instead of starting a new one.
            Default is `False`.

        Yields
        ------
        result : `IteratorResult`
            A named tuple (`dynesty.utils.IteratorResult`) describing the
            new dead point, with the following fields:

            worst : int
                Index of the live point with the worst likelihood. This is our
                new dead point sample.

            ustar : `~numpy.ndarray` with shape (ndim,)
                Position of the sample.

            vstar : `~numpy.ndarray` with shape (ndim,)
                Transformed position of the sample.

            loglstar : float
                Ln(likelihood) of the sample.

            logvol : float
                Ln(prior volume) within the sample.

            logwt : float
                Ln(weight) of the sample.

            logz : float
                Cumulative ln(evidence) up to the sample (inclusive).

            h : float
                Cumulative information up to the sample (inclusive).

            nc : int
                Number of likelihood calls performed before the new
                live point was accepted.

            worst_it : int
                Iteration when the live (now dead) point was originally
                proposed.

            boundidx : int
                Index of the bound the dead point was originally drawn from.

            bounditer : int
                Index of the bound being used at the current iteration.

            eff : float
                The cumulative sampling efficiency (in percent).

            delta_logz : float
                The estimated remaining evidence expressed as the ln(ratio)
                of the current evidence.

            blob : object
                The blob returned by the log-likelihood for the sample (if
                `blob=True`, otherwise `None`).

            proposal_stats : dict
                Statistics of the internal sampler proposal of the sample
                (e.g. the number of accepted/rejected steps).

        """
        # Initialize inputs.
        maxcall = maxcall or sys.maxsize
        maxiter = maxiter or sys.maxsize
        nlive = nlive or self.nlive0
        update_interval = self.__get_update_interval(update_interval, nlive)
        if nlive <= 2 * self.ncdim:
            warnings.warn("Beware: `nlive_init <= 2 * ndim`!")
        self.save_bounds = save_bounds

        if not resume:
            (self.live_u, self.live_v, self.live_logl,
             blobs), logvol_init, init_ncalls = _initialize_live_points(
                 live_points,
                 self.prior_transform,
                 self.loglikelihood,
                 self.mapper,
                 nlive=nlive,
                 ndim=self.ndim,
                 rstate=self.rstate,
                 blob=self.blob,
                 use_pool_ptform=self.use_pool_ptform,
                 use_pool_logl=self.use_pool_logl)
            if self.blob:
                self.live_blobs = blobs
            else:
                self.live_blobs = None
            self.nlive_init = len(self.live_u)

            # (Re-)bundle live points.
            live_points = [
                self.live_u, self.live_v, self.live_logl, self.live_blobs
            ]
            self.live_init = [np.array(_) for _ in live_points]
            self.ncall += init_ncalls
            self.live_bound = np.zeros(self.nlive_init, dtype=int)
            self.live_it = np.zeros(self.nlive_init, dtype=int)

            bounding = self.bounding

            if first_update is None:
                first_update = self.first_bound_update

            self.sampler = Sampler(self.loglikelihood,
                                   self.prior_transform,
                                   self.ndim,
                                   self.live_init,
                                   self.sampling,
                                   bounding,
                                   bound_update_interval=update_interval,
                                   first_bound_update=first_update,
                                   rstate=self.rstate,
                                   queue_size=self.queue_size,
                                   pool=self.pool,
                                   use_pool=self.use_pool,
                                   ncdim=self.ncdim,
                                   bound_bootstrap=self.bound_bootstrap,
                                   bound_enlarge=self.bound_enlarge,
                                   blob=self.blob,
                                   logvol_init=logvol_init)
            self.logvol_init = logvol_init
            self.bound_list = self.sampler.bound_list
            self.internal_state = DynamicSamplerStatesEnum.LIVEPOINTSINIT
            # Run the sampler internally as a generator.
        for it, results in enumerate(
                self.sampler.sample(maxiter=maxiter,
                                    maxcall=maxcall,
                                    logl_max=logl_max,
                                    dlogz=dlogz,
                                    save_bounds=save_bounds,
                                    resume=resume)):
            # Grab results.

            # Save our base run (which we will use later).
            add_info = dict(id=results.worst,
                            u=results.ustar,
                            v=results.vstar,
                            logl=results.loglstar,
                            logvol=results.logvol,
                            logwt=results.logwt,
                            logz=results.logz,
                            h=results.h,
                            nc=results.nc,
                            it=results.worst_it,
                            n=self.nlive_init,
                            blob=results.blob,
                            boundidx=results.boundidx,
                            bounditer=results.bounditer,
                            scale=self.sampler.internal_sampler.scale,
                            proposal_stats=results.proposal_stats)

            self.base_run.append(add_info)
            self.saved_run.append(add_info)

            # Increment relevant counters.
            self.ncall += results.nc
            self.eff = 100. * self.it / self.ncall
            self.it += 1
            self.internal_state = DynamicSamplerStatesEnum.INBASE
            yield IteratorResult(worst=results.worst,
                                 ustar=results.ustar,
                                 vstar=results.vstar,
                                 loglstar=results.loglstar,
                                 logvol=results.logvol,
                                 logwt=results.logwt,
                                 logz=results.logz,
                                 h=results.h,
                                 nc=results.nc,
                                 blob=results.blob,
                                 worst_it=results.worst_it,
                                 boundidx=results.boundidx,
                                 bounditer=results.bounditer,
                                 eff=self.eff,
                                 delta_logz=results.delta_logz,
                                 proposal_stats=results.proposal_stats)
        self.internal_state = DynamicSamplerStatesEnum.INBASEADDLIVE
        for it, results in enumerate(self.sampler.add_live_points()):
            # Grab results.

            add_info = dict(id=results.worst,
                            u=results.ustar,
                            v=results.vstar,
                            logl=results.loglstar,
                            logvol=results.logvol,
                            logwt=results.logwt,
                            logz=results.logz,
                            h=results.h,
                            blob=results.blob,
                            nc=results.nc,
                            it=results.worst_it,
                            n=self.nlive_init - it,
                            boundidx=results.boundidx,
                            bounditer=results.bounditer,
                            scale=self.sampler.internal_sampler.scale,
                            proposal_stats=None)

            self.base_run.append(add_info)
            self.saved_run.append(add_info)

            # Increment relevant counters.
            self.eff = 100. * self.it / self.ncall
            self.it += 1
            yield IteratorResult(worst=results.worst,
                                 ustar=results.ustar,
                                 vstar=results.vstar,
                                 loglstar=results.loglstar,
                                 logvol=results.logvol,
                                 logwt=results.logwt,
                                 logz=results.logz,
                                 h=results.h,
                                 blob=results.blob,
                                 nc=results.nc,
                                 worst_it=results.worst_it,
                                 boundidx=results.boundidx,
                                 bounditer=results.bounditer,
                                 eff=self.eff,
                                 delta_logz=results.delta_logz,
                                 proposal_stats=None)
        new_vals = {}
        (new_vals['logwt'], new_vals['logz'], _,
         new_vals['h']) = compute_integrals(
             logl=self.saved_run['logl'],
             logvol=self.saved_run['logvol'],
             logvol_init=self.logvol_init)
        for curk in ['logwt', 'logz', 'h']:
            self.saved_run[curk] = new_vals[curk].tolist()
            self.base_run[curk] = new_vals[curk].tolist()

        self.saved_run['batch'] = np.zeros(len(self.saved_run['id']),
                                           dtype=int)  # batch

        self.saved_run['batch_nlive'].append(self.nlive_init)  # initial nlive
        self.saved_run['batch_proposal_stats'].append(None)
        self.saved_run['batch_logl_bounds'].append(
            (-np.inf, np.inf))  # initial bounds

        # take a copy of the list so that batches can extend it
        # without touching the base sampler
        self.bound_list = list(self.sampler.bound_list)

        self.internal_state = DynamicSamplerStatesEnum.BASE_DONE

    def sample_batch(self,
                     dlogz=0.01,
                     nlive_new=None,
                     update_interval=None,
                     logl_bounds=None,
                     maxiter=None,
                     maxcall=None,
                     save_bounds=True,
                     resume=False):
        """
        Generate an additional series of nested samples that will be combined
        with the previous set of dead points. Works by hacking the internal
        `sampler` object.
        Instantiates a generator that will be called by the user.

        Parameters
        ----------
        nlive_new : int
            Number of new live points to be added. Default is the `nlive0`
            value (the number of live points given at initialization).

        update_interval : int or float, optional
            If an integer is passed, only update the bounding distribution
            every `update_interval`-th likelihood call. If a float is passed,
            update the bound after every `round(update_interval * nlive)`-th
            likelihood call. Larger update intervals can be more efficient
            when the likelihood function is quick to evaluate. If no value is
            provided, defaults to the value passed during initialization.

        logl_bounds : tuple of size (2,), optional
            The ln(likelihood) bounds used to bracket the run. If `None`,
            the batch starts from the prior (lower bound `-inf`) and the
            upper bound is the ln(likelihood) of the last saved sample
            whose ln(prior volume) is below the final ln(prior volume)
            of the previous samples plus `ln(nlive_new)`.

        maxiter : int, optional
            Maximum number of iterations. Iteration may stop earlier if the
            termination condition is reached. Default is `sys.maxsize`
            (no limit).

        maxcall : int, optional
            Maximum number of likelihood evaluations. Iteration may stop
            earlier if termination condition is reached. Default is
            `sys.maxsize` (no limit).

        save_bounds : bool, optional
            Whether or not to save past distributions used to bound
            the live points internally.
            If the bounds of the base run or of any batch are not saved,
            the results do not include the bounds (`bound`, `bound_iter`,
            `samples_bound`). Default is `True`.

        dlogz : float, optional
            The stopping point in terms of remaining delta(logz) of the
            batch run (see :meth:`~dynesty.sampler.Sampler.sample`).
            Default is `0.01`.

        resume : bool, optional
            If `True`, continue a previously interrupted run (e.g. one
            restored from a checkpoint file) instead of starting a new one.
            Default is `False`.

        Yields
        ------
        result : `IteratorResultShort`
            A named tuple (`dynesty.utils.IteratorResultShort`) describing
            the new dead point (or, at the start of the batch, a new live
            point), with the following fields:

            worst : int
                Index of the live point with the worst likelihood. This is our
                new dead point sample. **Negative values indicate the index
                of a new live point generated when initializing a new batch.**

            ustar : `~numpy.ndarray` with shape (ndim,)
                Position of the sample.

            vstar : `~numpy.ndarray` with shape (ndim,)
                Transformed position of the sample.

            loglstar : float
                Ln(likelihood) of the sample.

            nc : int
                Number of likelihood calls performed before the new
                live point was accepted.

            worst_it : int
                Iteration when the live (now dead) point was originally
                proposed.

            boundidx : int
                Index of the bound the dead point was originally drawn from.

            bounditer : int
                Index of the bound being used at the current iteration.

            eff : float
                The cumulative sampling efficiency (in percent).

            delta_logz : float
                The estimated remaining evidence expressed as the ln(ratio)
                of the current evidence.

            proposal_stats : dict
                Statistics of the internal sampler proposal of the sample.

        """

        # Initialize default values.
        maxcall = maxcall or sys.maxsize
        maxiter = maxiter or sys.maxsize

        nlive_new = nlive_new or self.nlive0

        if nlive_new <= 2 * self.ncdim:
            warnings.warn("Beware: `nlive_batch <= 2 * ndim`!")
        if not save_bounds:
            # the bound indices of all the samples can only be
            # interpreted if the bounds of every part of the run are kept
            self.save_bounds = False

        # In the following code we are carefully trying to store everything
        # in attributes of batch_sampler rather than have individual
        # variables as otherwise we can't resume properly
        if not resume:
            update_interval = self.__get_update_interval(
                update_interval, nlive_new)
            (batch_sampler, ncall, niter, logl_min,
             logl_max) = _configure_batch_sampler(
                 self,
                 nlive_new,
                 update_interval=update_interval,
                 logl_bounds=logl_bounds,
                 save_bounds=save_bounds)
            self.batch_sampler = batch_sampler
            # the batch sampler records bound indices relative to its
            # own bound_list; they are shifted by this offset when stored
            # so that they index the combined list of all bounds
            batch_sampler.bound_offset = len(self.bound_list)

            self.new_logl_min, self.new_logl_max = logl_min, logl_max
            # Reset "new" results.
            self.new_run = RunRecord(dynamic=True)
            self.ncall += ncall
            self.new_run['batch_proposal_stats'].append(
                batch_sampler.live_proposal_stats)
            batch_sampler.it0 = self.it
            it0 = self.it
            # The tricky thing here is that we have here two sets of
            # iterations.
            # We have iterations of the batch_sampler and a parent
            # sampler and we need to make sure we translate one to another
            maxcall_left = maxcall - ncall
            maxiter_left = maxiter - niter
        else:
            batch_sampler = self.batch_sampler
            it0 = batch_sampler.it0
            logl_min, logl_max = self.new_logl_min, self.new_logl_max
            maxcall_left = maxcall
            maxiter_left = maxiter
            # I have decided that maxcall/maxiter_left will not be preserved
            # if interrupted and resumed

        for _ in range(len(batch_sampler.first_points)):
            yield batch_sampler.first_points.pop(0)
            # these yields are just for printing
            # we are not actually storing those in new_run
            # because we're not sampling yet, we've just
            # set up nlive_new points above our logl_min boundary
            # The reason why I'm popping the items is to ensure if we
            # are interrupted and then resume we don't start again

        iterated_batch = False
        # To identify if the loop below was executed or not

        for it, results in enumerate(
                batch_sampler.sample(dlogz=dlogz,
                                     logl_max=logl_max,
                                     maxiter=maxiter_left,
                                     maxcall=maxcall_left,
                                     save_bounds=save_bounds,
                                     resume=resume)):
            # Save results.
            D = dict(id=results.worst,
                     u=results.ustar,
                     v=results.vstar,
                     logl=results.loglstar,
                     nc=results.nc,
                     it=results.worst_it + it0,
                     blob=results.blob,
                     n=nlive_new,
                     boundidx=results.boundidx + batch_sampler.bound_offset,
                     bounditer=results.bounditer + batch_sampler.bound_offset,
                     scale=batch_sampler.internal_sampler.scale,
                     proposal_stats=results.proposal_stats)
            self.new_run.append(D)
            # Increment relevant counters.
            self.ncall += results.nc
            self.eff = 100. * self.it / self.ncall
            self.it += 1
            maxiter_left -= 1
            maxcall_left -= results.nc
            iterated_batch = True
            self.internal_state = DynamicSamplerStatesEnum.INBATCH

            # These yields will be just for printing
            yield IteratorResultShort(worst=results.worst,
                                      ustar=results.ustar,
                                      vstar=results.vstar,
                                      loglstar=results.loglstar,
                                      nc=results.nc,
                                      worst_it=results.worst_it + it0,
                                      boundidx=results.boundidx +
                                      batch_sampler.bound_offset,
                                      bounditer=results.bounditer +
                                      batch_sampler.bound_offset,
                                      eff=self.eff,
                                      delta_logz=results.delta_logz,
                                      proposal_stats=results.proposal_stats)
        if iterated_batch and results.loglstar < logl_max and np.isfinite(
                logl_max) and maxiter_left > 0 and maxcall_left > 0:
            warnings.warn('Warning. The maximum likelihood not reached '
                          'in the batch. '
                          'You may not have enough livepoints and/or have '
                          'highly multi-modal distribution')
        self.internal_state = DynamicSamplerStatesEnum.INBATCHADDLIVE

        if not iterated_batch and len(batch_sampler.saved_run['logl']) == 0:
            # This is a special case *if* we only sampled the initial
            # livepoints but never did sample after
            batch_sampler.saved_run['logvol'] = [-np.inf]
            batch_sampler.saved_run['logl'] = [logl_min]
            batch_sampler.saved_run['logz'] = [-1e100]
            batch_sampler.saved_run['h'] = [0]
        for it, results in enumerate(batch_sampler.add_live_points()):
            # Save results.
            D = dict(id=results.worst,
                     u=results.ustar,
                     v=results.vstar,
                     logl=results.loglstar,
                     nc=results.nc,
                     it=results.worst_it + it0,
                     n=nlive_new - it,
                     blob=results.blob,
                     boundidx=results.boundidx + batch_sampler.bound_offset,
                     bounditer=results.bounditer + batch_sampler.bound_offset,
                     scale=batch_sampler.internal_sampler.scale,
                     proposal_stats=None)
            self.new_run.append(D)

            # Increment relevant counters.
            self.eff = 100. * self.it / self.ncall
            self.it += 1
            # These yields will be just for printing
            yield IteratorResultShort(worst=results.worst,
                                      ustar=results.ustar,
                                      vstar=results.vstar,
                                      loglstar=results.loglstar,
                                      nc=results.nc,
                                      worst_it=results.worst_it + it0,
                                      boundidx=results.boundidx +
                                      batch_sampler.bound_offset,
                                      bounditer=results.bounditer +
                                      batch_sampler.bound_offset,
                                      eff=self.eff,
                                      delta_logz=np.nan,
                                      proposal_stats=None)
        self.new_logvol_init = batch_sampler.logvol_init
        if batch_sampler.save_bounds:
            self.bound_list.extend(batch_sampler.bound_list)
        del self.batch_sampler
        self.batch_sampler = None

    def combine_runs(self):
        """ Merge the most recent run into the previous (combined) run by
        "stepping through" both runs simultaneously."""

        # Make sure we have a run to add.
        if len(self.new_run['id']) == 0:
            raise ValueError("No new samples are currently saved.")

        # Grab results from saved run.
        saved_d = {}
        new_d = {}

        for k in [
                'id', 'u', 'v', 'logl', 'nc', 'boundidx', 'it', 'bounditer',
                'n', 'scale', 'blob', 'logvol', 'proposal_stats'
        ]:
            saved_d[k] = np.array(self.saved_run[k])
            new_d[k] = np.array(self.new_run[k])

        saved_d['batch'] = np.array(self.saved_run['batch'])
        nsaved = len(saved_d['n'])

        new_d['id'] = new_d['id'] + max(saved_d['id']) + 1
        nnew = len(new_d['n'])
        llmin, llmax = self.new_logl_min, self.new_logl_max

        old_batch_logl_bounds = self.saved_run['batch_logl_bounds']
        old_batch_nlive = self.saved_run['batch_nlive']
        batch_proposal_stats = (self.saved_run['batch_proposal_stats'] +
                                self.new_run['batch_proposal_stats'])
        # Reset saved results.
        del self.saved_run
        self.saved_run = RunRecord(dynamic=True)

        # Start our counters at the beginning of each set of dead points.
        idx_saved, idx_new = 0, 0  # start of our dead points
        logl_s, logl_n = saved_d['logl'][idx_saved], new_d['logl'][idx_new]
        nlive_s, nlive_n = saved_d['n'][idx_saved], new_d['n'][idx_new]

        # Iteratively walk through both set of samples to simulate
        # a combined run.
        ntot = nsaved + nnew
        for _ in range(ntot):
            if logl_s > self.new_logl_min:
                # If our saved samples are past the lower log-likelihood
                # bound, both runs are now "active" and should be used.
                nlive = nlive_s + nlive_n
            else:
                # If instead our collection of dead points are below
                # the bound, just use our collection of saved samples.
                nlive = nlive_s
            add_info = {}

            # Increment our position along depending on
            # which dead point (saved or new) is worse.
            if logl_s <= logl_n:
                add_info['batch'] = saved_d['batch'][idx_saved]
                add_source = saved_d
                add_idx = int(idx_saved)
                idx_saved += 1
            else:
                add_info['batch'] = self.batch + 1
                add_source = new_d
                add_idx = int(idx_new)
                idx_new += 1

            for k in [
                    'id', 'u', 'v', 'logl', 'nc', 'boundidx', 'it',
                    'bounditer', 'scale', 'blob', 'proposal_stats'
            ]:
                add_info[k] = add_source[k][add_idx]
            self.saved_run.append(add_info)
            self.saved_run['n'].append(nlive)

            # Attempt to step along our samples. If we're out of samples,
            # set values to defaults.
            try:
                logl_s = saved_d['logl'][idx_saved]
                nlive_s = saved_d['n'][idx_saved]
            except IndexError:
                logl_s = np.inf
                nlive_s = 0
            try:
                logl_n = new_d['logl'][idx_new]
                nlive_n = new_d['n'][idx_new]
            except IndexError:
                logl_n = np.inf
                nlive_n = 0

        if self.new_logl_min == -np.inf:
            # The new batch was sampled from the whole prior, so its
            # initial volume estimate is combined with the current one
            # in the same way as _merge_two() merges independent runs,
            # weighting by the numbers of prior-sampled live points.
            nlive_prior = sum(n for n, b in zip(old_batch_nlive,
                                                old_batch_logl_bounds)
                              if b[0] == -np.inf)
            self.logvol_init = _combine_logvol_inits(
                [self.logvol_init, self.new_logvol_init],
                [nlive_prior, max(new_d['n'])])

        plateau_mode = False
        plateau_counter = 0
        plateau_logdvol = 0
        logvol = self.logvol_init
        logl_array = np.array(self.saved_run['logl'])
        nlive_array = np.array(self.saved_run['n'])

        for i, (cur_logl, nlive) in enumerate(zip(logl_array, nlive_array)):
            # Save the number of live points and expected ln(volume).
            if (not plateau_mode and i != len(nlive_array) - 1
                    and logl_array[i] == logl_array[i + 1]):
                plateau_mask = logl_array[i:] == cur_logl
                nplateau = plateau_mask.sum()
                if nplateau > 1:
                    # the number of live points should not change throughout
                    # the plateau unless we are also merging it with the run
                    # where the plateau is explored through final points,
                    # i.e. when the number of live-points decreases.
                    plateau_counter = nplateau
                    plateau_logdvol = logvol + np.log(1. / (nlive + 1))
                    plateau_mode = True
            if not plateau_mode:
                logvol -= math.log((nlive + 1.) / nlive)
            else:
                logvol = logvol + np.log1p(-np.exp(plateau_logdvol - logvol))
            self.saved_run['logvol'].append(logvol)
            if plateau_mode:
                plateau_counter -= 1
                if plateau_counter == 0:
                    plateau_mode = False
        # ensure that we correctly merged

        assert self.saved_run['logl'][0] == min(new_d['logl'][0],
                                                saved_d['logl'][0])
        assert self.saved_run['logl'][-1] == max(new_d['logl'][-1],
                                                 saved_d['logl'][-1])

        new_logwt, new_logz, _, new_h = compute_integrals(
            logl=self.saved_run['logl'],
            logvol=self.saved_run['logvol'],
            logvol_init=self.logvol_init)
        self.saved_run['logwt'].extend(new_logwt.tolist())
        self.saved_run['logz'].extend(new_logz.tolist())
        self.saved_run['h'].extend(new_h.tolist())

        # Reset results.
        self.new_run = None
        self.new_logvol_init = 0.
        self.new_logl_min, self.new_logl_max = -np.inf, np.inf

        # Increment batch counter.
        self.batch += 1

        # Saved batch quantities.
        self.saved_run['batch_nlive'] = old_batch_nlive + [(max(new_d['n']))]
        self.saved_run['batch_logl_bounds'] = old_batch_logl_bounds + [(
            (llmin, llmax))]
        self.saved_run['batch_proposal_stats'] = batch_proposal_stats

    def run_nested(self,
                   nlive_init=None,
                   maxiter_init=None,
                   maxcall_init=None,
                   dlogz_init=0.01,
                   logl_max_init=np.inf,
                   nlive_batch=None,
                   wt_function=None,
                   wt_kwargs=None,
                   maxiter_batch=None,
                   maxcall_batch=None,
                   maxiter=None,
                   maxcall=None,
                   maxbatch=None,
                   n_effective=None,
                   stop_function=None,
                   stop_kwargs=None,
                   use_stop=True,
                   save_bounds=True,
                   print_progress=True,
                   print_func=None,
                   live_points=None,
                   resume=False,
                   checkpoint_file=None,
                   checkpoint_every=60):
        """
        **The main dynamic nested sampling loop.** After an initial "baseline"
        run using a constant number of live points, dynamically allocates
        additional (nested) samples to optimize a specified weight function
        until a specified stopping criterion is reached.

        Parameters
        ----------
        nlive_init : int, optional
            The number of live points used during the initial ("baseline")
            nested sampling run. Default is the number provided at
            initialization

        maxiter_init : int, optional
            Maximum number of iterations for the initial baseline nested
            sampling run. Iteration may stop earlier if the
            termination condition is reached. Default is `sys.maxsize`
            (no limit).

        maxcall_init : int, optional
            Maximum number of likelihood evaluations for the initial
            baseline nested sampling run. Iteration may stop earlier
            if the termination condition is reached. Default is `sys.maxsize`
            (no limit).

        dlogz_init : float, optional
            The baseline run will stop when the estimated contribution of the
            remaining prior volume to the total evidence falls below
            this threshold. Explicitly, the stopping criterion is
            `ln(z + z_est) - ln(z) < dlogz`, where `z` is the current
            evidence from all saved samples and `z_est` is the estimated
            contribution from the remaining volume. The default is
            `0.01`.

        logl_max_init : float, optional
            The baseline run will stop when the sampled ln(likelihood) exceeds
            this threshold. Default is no bound (`np.inf`).

        nlive_batch : int, optional
            The number of live points used when adding additional samples
            from a nested sampling run within each batch. Default is the
            number provided at init

        wt_function : func, optional
            A cost function that takes a :class:`Results` instance
            and returns a log-likelihood range over which a new batch of
            samples should be generated. The default function simply
            computes a weighted average of the posterior and evidence
            information content as::

                weight = pfrac * pweight + (1. - pfrac) * zweight

        wt_kwargs : dict, optional
            Extra arguments to be passed to the weight function.

        maxiter_batch : int, optional
            Maximum number of iterations for the nested
            sampling run within each batch. Iteration may stop earlier
            if the termination condition is reached. Default is `sys.maxsize`
            (no limit).

        maxcall_batch : int, optional
            Maximum number of likelihood evaluations for the nested
            sampling run within each batch. Iteration may stop earlier
            if the termination condition is reached. Default is `sys.maxsize`
            (no limit).

        maxiter : int, optional
            Maximum number of iterations allowed. Default is `sys.maxsize`
            (no limit).

        maxcall : int, optional
            Maximum number of likelihood evaluations allowed.
            Default is `sys.maxsize` (no limit).

        maxbatch : int, optional
            Maximum number of batches allowed. Default is `sys.maxsize`
            (no limit).

        n_effective : int, optional
            Minimum number of effective posterior samples needed during the
            entire run. If the estimated "effective sample size" (ESS)
            exceeds this number, sampling will terminate.
            This sets `target_n_effective` of the default
            :meth:`stopping_function` and is ignored with a custom
            `stop_function`. Default is max(10000, ndim^2)

        stop_function : func, optional
            A function that decides whether to stop adding batches. It is
            called as ``stop_function(results, stop_kwargs, rstate=rstate,
            mapper=mapper, return_vals=True)`` and must return a tuple
            ``(stop, stop_vals)``, where `stop` is a boolean that is `True`
            if we have collected enough samples and ``stop_vals[2]`` is the
            stopping value shown in the progress output.
            Default is :meth:`stopping_function`.

        stop_kwargs : dict, optional
            Extra arguments to be passed to the stopping function.

        use_stop : bool, optional
            Whether to evaluate our stopping function after each batch.
            Disabling this can improve performance if other stopping criteria
            such as :data:`maxcall` are already specified. Default is `True`.

        save_bounds : bool, optional
            Whether or not to save distributions used to bound
            the live points internally during the base run and the batches.
            If the bounds of the base run or of any batch are not saved,
            the results do not include the bounds (`bound`, `bound_iter`,
            `samples_bound`). Default is `True`.

        print_progress : bool, optional
            Whether to output a simple summary of the current run that
            updates each iteration. Default is `True`.

        print_func : function, optional
            A function that prints out the current state of the sampler.
            If not provided, the default :func:`~dynesty.utils.print_fn` is used.

        live_points : list of 3 `~numpy.ndarray` each with shape (nlive, ndim)
            and optionally list of blobs associated with these likelihood calls
            (if blob=True in the sampler)
            A set of live points used to initialize the nested sampling run.
            Contains `live_u`, the coordinates on the unit cube, `live_v`, the
            transformed variables, and `live_logl`, the associated
            loglikelihoods. By default, if these are not provided the initial
            set of live points will be drawn from the unit `ndim`-cube.
            **WARNING: It is crucial that the initial set of live points have
            been sampled from the prior. Failure to provide a set of valid
            live points will lead to incorrect results.**

        resume : bool, optional
            If resume is set to true, we will try to resume a previously
            interrupted run
        checkpoint_file : string, optional
            if not None The state of the sampler will be saved into this
            file every checkpoint_every seconds
        checkpoint_every : float, optional
            The number of seconds between checkpoints that will save
            the internal state of the sampler. Default is `60`.
        """

        # Initialize values.
        maxcall = sys.maxsize if maxcall is None else maxcall
        maxiter = sys.maxsize if maxiter is None else maxiter
        maxiter_batch = sys.maxsize if maxiter_batch is None else maxiter_batch
        maxcall_batch = sys.maxsize if maxcall_batch is None else maxcall_batch
        maxbatch = sys.maxsize if maxbatch is None else maxbatch
        maxiter_init = sys.maxsize if maxiter_init is None else maxiter_init
        maxcall_init = sys.maxsize if maxcall_init is None else maxcall_init
        wt_function = wt_function or weight_function
        wt_kwargs = {} if wt_kwargs is None else wt_kwargs

        # copy, so that we do not modify the user's dictionary
        stop_kwargs = dict(stop_kwargs or {})
        if stop_function is None:
            stop_function = stopping_function
            if n_effective is not None:
                if stop_kwargs.get('target_n_effective',
                                   n_effective) != n_effective:
                    raise ValueError(
                        f'n_effective={n_effective} is inconsistent with '
                        "stop_kwargs['target_n_effective']="
                        f"{stop_kwargs['target_n_effective']}")
                stop_kwargs['target_n_effective'] = n_effective
        elif n_effective is not None:
            warnings.warn('n_effective is ignored when a custom '
                          'stop_function is used')
        nlive_init = nlive_init or self.nlive0
        nlive_batch = nlive_batch or self.nlive0

        # Run the main dynamic nested sampling loop.
        ncall = self.ncall

        niter = self.it - 1
        logl_bounds = (-np.inf, np.inf)
        maxcall_init = min(maxcall_init, maxcall)  # set max calls
        maxiter_init = min(maxiter_init, maxiter)  # set max iterations

        # run_nested can only be run in 3 cases
        # * resuming interrupted run
        # * starting a new run from fresh object
        # * running longer after the previously finished run (i.e. add batches)
        if resume:
            if self.internal_state == DynamicSamplerStatesEnum.RUN_DONE:
                warnings.warn(
                    "You tried to resume the run that has ended successfully."
                    "This is not supported. No sampling was performed",
                    RuntimeWarning)
                return
        else:
            if self.internal_state not in [
                    DynamicSamplerStatesEnum.INIT,
                    DynamicSamplerStatesEnum.RUN_DONE
            ]:
                warnings.warn(
                    "You tried to run_nested() again from unclear sampler "
                    "state. This is not supported. "
                    "No sampling was performed.", RuntimeWarning)
                return

        # Baseline run.
        pbar, print_func = get_print_func(print_func,
                                          print_progress,
                                          initial=self.it - 1)
        self.checkpoint_timer = DelayTimer(checkpoint_every)
        try:
            # the init should be the first default stage, all other ones
            # are possible if we are resuming
            if self.internal_state in [
                    DynamicSamplerStatesEnum.INIT,
                    DynamicSamplerStatesEnum.LIVEPOINTSINIT,
                    DynamicSamplerStatesEnum.INBASE,
                    DynamicSamplerStatesEnum.INBASEADDLIVE,
            ]:
                for results in self.sample_initial(nlive=nlive_init,
                                                   dlogz=dlogz_init,
                                                   save_bounds=save_bounds,
                                                   maxcall=maxcall_init,
                                                   maxiter=maxiter_init,
                                                   logl_max=logl_max_init,
                                                   live_points=live_points,
                                                   resume=resume):
                    if resume:
                        resume = False
                    ncall += results.nc
                    niter += 1
                    if (checkpoint_file is not None and self.internal_state
                            != DynamicSamplerStatesEnum.INBASEADDLIVE
                            and self.checkpoint_timer.is_time()):
                        self.save(checkpoint_file)
                    # Print progress.
                    if print_progress:
                        print_func(results,
                                   niter,
                                   ncall,
                                   nbatch=0,
                                   dlogz=dlogz_init,
                                   logl_max=logl_max_init)
            for n in range(self.batch, maxbatch):
                # Update stopping criteria.
                res = self.results
                mcall = min(maxcall - ncall, maxcall_batch)
                miter = min(maxiter - niter, maxiter_batch)
                if mcall > 0 and miter > 0 and use_stop:
                    if self.use_pool_stopfn:
                        mapper = self.mapper
                    else:
                        mapper = map
                    stop, stop_vals = stop_function(res,
                                                    stop_kwargs,
                                                    rstate=self.rstate,
                                                    mapper=mapper,
                                                    return_vals=True)
                    stop_val = stop_vals[2]
                else:
                    stop = False
                    stop_val = np.nan

                # If we have likelihood calls remaining, iterations remaining,
                # and we have failed to hit the minimum ESS, run our batch.
                if mcall > 0 and miter > 0 and not stop:
                    # Compute our sampling bounds using the provided
                    # weight function.
                    passback = self.add_batch(nlive=nlive_batch,
                                              wt_function=wt_function,
                                              wt_kwargs=wt_kwargs,
                                              maxiter=miter,
                                              maxcall=mcall,
                                              save_bounds=save_bounds,
                                              print_progress=print_progress,
                                              print_func=print_func,
                                              stop_val=stop_val,
                                              resume=resume,
                                              checkpoint_file=checkpoint_file)
                    if resume:
                        # The assumption here is after the first resume
                        # iteration we will proceed as normal
                        resume = False
                    ncall, niter, logl_bounds, results = passback
                elif logl_bounds[1] != np.inf:
                    # We ran at least one batch and now we're done!
                    if print_progress:
                        print_func(results,
                                   niter,
                                   ncall,
                                   nbatch=n,
                                   stop_val=stop_val,
                                   logl_min=logl_bounds[0],
                                   logl_max=logl_bounds[1])
                    break
                else:
                    # We didn't run a single batch but now we're done!
                    break
            self.internal_state = DynamicSamplerStatesEnum.RUN_DONE
            if checkpoint_file is not None:
                # In the very end I save the checkpoint no matter
                # the timing
                self.save(checkpoint_file)
        finally:
            if pbar is not None:
                pbar.close()
            self.loglikelihood.history_save()

    def add_batch(self,
                  nlive=None,
                  dlogz=1e-2,
                  mode='weight',
                  wt_function=None,
                  wt_kwargs=None,
                  maxiter=None,
                  maxcall=None,
                  logl_bounds=None,
                  save_bounds=True,
                  print_progress=True,
                  print_func=None,
                  stop_val=None,
                  resume=False,
                  checkpoint_file=None,
                  checkpoint_every=None):
        """
        Allocate an additional batch of (nested) samples based on
        the combined set of previous samples using the specified
        weight function.

        Parameters
        ----------
        nlive : int, optional
            The number of live points used when adding additional samples
            in the batch. Default is the number of live points given at
            initialization (`nlive0`).

        mode : string, optional
            How to allocate a new batch.
            The possible values are 'auto', 'weight', 'full', 'manual'.
            'weight' means to use the weight_function to decide the optimal
            logl range.
            'full' means sample the whole posterior again.
            'auto' means choose automatically, which currently means using
            'weight'.
            'manual' means that logl_bounds need to be explicitly specified.

        wt_function : func, optional
            A cost function that takes a `Results` instance
            and returns a log-likelihood range over which a new batch of
            samples should be generated. The default function simply
            computes a weighted average of the posterior and evidence
            information content as::

                weight = pfrac * pweight + (1. - pfrac) * zweight

        wt_kwargs : dict, optional
            Extra arguments to be passed to the weight function.

        maxiter : int, optional
            Maximum number of iterations allowed. Default is `sys.maxsize`
            (no limit).

        maxcall : int, optional
            Maximum number of likelihood evaluations allowed.
            Default is `sys.maxsize` (no limit).

        logl_bounds : tuple of size (2,), optional
            The ln(likelihood) bounds used to bracket the run. Required
            for (and only allowed with) `mode='manual'`. With the
            `'weight'`/`'auto'` modes the bounds are determined by
            `wt_function`, and with `'full'` the whole prior is sampled.

        save_bounds : bool, optional
            Whether or not to save distributions used to bound
            the live points internally during the batch.
            If the bounds of the base run or of any batch are not saved,
            the results do not include the bounds (`bound`, `bound_iter`,
            `samples_bound`). Default is `True`.

        print_progress : bool, optional
            Whether to output a simple summary of the current run that
            updates each iteration. Default is `True`.

        print_func : function, optional
            A function that prints out the current state of the sampler.
            If not provided, the default :func:`~dynesty.utils.print_fn` is used.

        stop_val : float, optional
            The value of the stopping criteria to be passed to
            :meth:`print_func`. Used internally within :meth:`run_nested` to
            keep track of progress.

        dlogz : float, optional
            The stopping point in terms of remaining delta(logz) of the
            batch run (see :meth:`~dynesty.sampler.Sampler.sample`).
            Default is `0.01`.

        resume : bool, optional
            If resume is set to true, we will try to resume a previously
            interrupted run
        checkpoint_file : string, optional
            if not None The state of the sampler will be saved into this
            file every checkpoint_every seconds
        checkpoint_every : float, optional
            The number of seconds between checkpoints that will save
            the internal state of the sampler. If this is None, we
            we will use the timer created in run_nested()

        Returns
        -------
        ncall : int
            The total number of likelihood calls of the run after the batch.

        niter : int
            The total number of iterations of the run after the batch.

        logl_bounds : tuple of size (2,) or None
            The ln(likelihood) bounds requested for the batch (`None` for
            `mode='full'`).

        results : `IteratorResult`
            The last iteration result of the batch (used for printing).
        """

        # Initialize values.
        maxcall = sys.maxsize if maxcall is None else maxcall
        maxiter = sys.maxsize if maxiter is None else maxiter
        wt_function = wt_function or weight_function
        wt_kwargs = wt_kwargs or {}
        stop_val = np.nan if stop_val is None else stop_val

        res = self.results

        if mode not in ('auto', 'weight', 'full', 'manual'):
            raise ValueError(f"Unknown add_batch mode '{mode}'; must be one "
                             "of 'auto', 'weight', 'full', 'manual'")
        if mode != 'manual' and logl_bounds is not None:
            raise RuntimeError(
                "specified logl_bounds are only allowed for manual mode")
        if mode == 'manual' and logl_bounds is None:
            raise RuntimeError(
                "logl_bounds need to be specified for manual mode")
        if mode == 'auto' or mode == 'weight':
            logl_bounds = wt_function(res, wt_kwargs)
        # this is just for printing
        if logl_bounds is None:
            logl_min, logl_max = -np.inf, np.inf
        else:
            logl_min, logl_max = logl_bounds
        # For printing as well, we just display old logz here
        logz = res['logz'][-1]

        # If we have either likelihood calls or iterations remaining,
        # add our new batch of live points.
        ncall, niter, n = self.ncall, self.it - 1, self.batch
        if checkpoint_file is not None:
            # if checkpoint_every is provided we are assuming we are
            # running externally otherwise we are being run from run_nested
            # and in that case we use a global timer
            # We have to care about this because if our batches take
            # shorter than checkpoint_every we still would like to save
            if checkpoint_every is not None:
                timer = DelayTimer(checkpoint_every)
            else:
                timer = self.checkpoint_timer
        if maxcall > 0 and maxiter > 0:
            pbar, print_func = get_print_func(print_func, print_progress)
            try:
                results = None  # to silence pylint as
                # sample_batch() should return something given maxiter/maxcall
                for cur_results in self.sample_batch(nlive_new=nlive,
                                                     dlogz=dlogz,
                                                     logl_bounds=logl_bounds,
                                                     maxiter=maxiter,
                                                     maxcall=maxcall,
                                                     save_bounds=save_bounds,
                                                     resume=resume):
                    if resume:
                        # only one resume iteration, after that
                        # we switch to normal, although currently
                        # resume is not used anywhere after
                        resume = False
                    if cur_results.worst >= 0:
                        ncall += cur_results.nc
                        niter += 1

                    # Reorganize results.
                    results = IteratorResult(
                        worst=cur_results.worst,
                        ustar=cur_results.ustar,
                        vstar=cur_results.vstar,
                        loglstar=cur_results.loglstar,
                        blob=None,
                        logvol=np.nan,
                        logwt=np.nan,
                        logz=logz,
                        h=np.nan,
                        nc=cur_results.nc,
                        worst_it=cur_results.worst_it,
                        boundidx=cur_results.boundidx,
                        bounditer=cur_results.bounditer,
                        eff=cur_results.eff,
                        delta_logz=cur_results.delta_logz,
                        proposal_stats=cur_results.proposal_stats)

                    # Print progress.
                    if print_progress:
                        print_func(results,
                                   niter,
                                   ncall,
                                   nbatch=n + 1,
                                   dlogz=dlogz,
                                   stop_val=stop_val,
                                   logl_min=logl_min,
                                   logl_max=logl_max)
                    if (checkpoint_file is not None and self.internal_state
                            != DynamicSamplerStatesEnum.INBATCHADDLIVE
                            and self.internal_state
                            != DynamicSamplerStatesEnum.BATCH_DONE
                            and timer.is_time()):
                        # we do not save the state if we are finishing the
                        # batch run and we are just adding live-points in
                        # the end
                        self.save(checkpoint_file)
            finally:
                if pbar is not None:
                    pbar.close()
                self.loglikelihood.history_save()

            # Combine batch with previous runs.
            self.combine_runs()
            # Pass back info.
            self.internal_state = DynamicSamplerStatesEnum.BATCH_DONE
            return ncall, niter, logl_bounds, results
        else:
            raise RuntimeError(
                'add_batch called with no leftover function calls'
                'or iterations')
