"""
Convergence diagnostics for static and dynamic nested sampling runs.
Everything here only reads :class:`~dynesty.results.Results` objects.

Every sample is described by the likelihood threshold above which it was
drawn (its birth), its own likelihood (its death), and the earlier sample
from which its MCMC chain started (its parent). The live points at a threshold
are the samples born at or below it that die above it. Their number may change
in any way during the run.
"""

from collections import namedtuple

import numpy as np
from scipy import special

from .utils import _get_logvol_init, get_random_generator

__all__ = ["rhat", "rhat_profile", "rhat_runs"]

RhatResult = namedtuple('RhatResult',
                        ['rhat', 'pvalue', 'mean_error', 'ess', 'nfamilies'])
RhatProfile = namedtuple(
    'RhatProfile',
    ['logvol', 'nlive', 'rhat', 'pvalue', 'nfamilies', 'global_pvalue'])


def _log_volumes(birth, logl):
    """
    ln(prior volume) at the samples, sorted by logl, for any number of live
    points.
    """
    born = np.searchsorted(np.sort(birth), logl)
    nlive = born - np.arange(len(logl))
    return -np.cumsum(np.log1p(1 / nlive))


def _batches(results):
    """
    Split a run into its batches, each with a constant number of live points.
    A static run is a single batch.

    Yields the samples of the batch in the order in which they died and in the
    order in which they were born, the statistics of the chains that drew them
    in the order of birth (empty if there was no chain), the number of live
    points, and the likelihood threshold above which the first live points
    were drawn (-inf for the prior).
    """
    message = ('The live points cannot be reconstructed. The run must '
               'include the final live points (add_live=True) and must not '
               'be the output of merge_runs or resample_run, or of an older '
               'version.')
    if results.isdynamic():
        if ('batch_proposal_stats' not in results.keys() or len(
                results.batch_proposal_stats) != len(results.batch_nlive)):
            raise ValueError(message)
        if len(results.batch_nlive) == 0:
            raise ValueError('The first batch is not finished.')
        batches = [
            np.nonzero(results.samples_batch == i)[0]
            for i in range(len(results.batch_nlive))
        ]
        logl_mins = results.batch_logl_bounds[:, 0]
        info = zip(batches, results.batch_nlive, logl_mins,
                   results.batch_proposal_stats)
    else:
        info = [(np.arange(len(results.logl)), results.nlive, -np.inf, None)]
    stats = results.proposal_stats
    if stats is None:
        stats = [None] * len(results.logl)
    for died, nlive, logl_min, first in info:
        # the first live points were all born at the same iteration
        born = died[np.lexsort(
            (results.samples_id[died], results.samples_it[died]))]
        born_it = results.samples_it[born] - results.samples_it[born].min()
        expected = np.maximum(np.arange(len(died)) - nlive + 1, 0)
        # Every replacement and every first live point must be present
        # exactly once.
        if len(died) < nlive or not np.array_equal(born_it, expected):
            raise ValueError(message)
        if first is None:
            first, logl_min = [None] * nlive, -np.inf
        # the other statistics are stored with the sample that was replaced
        chains = list(first) + [stats[_] for _ in died[:-nlive]]
        yield died, born, [_ or {} for _ in chains], nlive, logl_min


def _random_starts(candidates, logvol, nlive, shape, rstate):
    """
    Draw starts for the chains that begin a batch in the same way as
    :class:`~dynesty.dynamicsampler.DynamicSampler`. It first draws a subset
    of the candidates, weighted by the prior volume, and then a point of that
    subset for each chain.
    """
    prob = np.exp(logvol - logvol.max())
    prob /= prob.sum()
    size = min(nlive, np.count_nonzero(prob))
    starts = np.empty(shape, dtype=int)
    for i in range(shape[1]):
        subset = rstate.choice(candidates, size=size, p=prob, replace=False)
        starts[:, i] = rstate.choice(subset, size=shape[0])
    return starts


def _first_copies(samples_u, members):
    """
    Look up samples by their position. A chain that never moved returns a copy
    of its start, and the first copy is in the same family as the others.
    """
    return {samples_u[_].tobytes(): _ for _ in members[::-1]}


def _genealogies(results, nperm, rstate, every=False):
    """
    Find where each sample came from, and draw random alternatives.

    Every random parent is drawn from the samples among which the actual one
    was chosen. For most chains these are the points of the same batch that
    were live and above the threshold. The chains that begin a batch in a
    dynamic run choose from a random subset of all the samples from the
    earlier batches above the lower likelihood bound.

    If every is True, random parents are also drawn for samples that did not
    come from a chain.

    Returns
    -------
    birth : array with shape (nsamples,)
        Likelihood threshold above which each sample was drawn.
    parent : array with shape (nsamples, 1 + nperm)
        Sample from which the chain started, or -1 if there was no chain. The
        first column is the actual genealogy.
    """
    logl = results.logl
    birth = np.empty(len(logl))
    parent = np.full((len(logl), 1 + nperm), -1)
    earlier = np.zeros(0, dtype=int)
    for died, born, chains, nlive, logl_min in _batches(results):
        logl_born, logl_died = logl[born], logl[died]
        birth[born[:nlive]] = logl_min
        birth[born[nlive:]] = logl_died[:-nlive]
        copies = _first_copies(results.samples_u, born)
        earlier_copies = _first_copies(results.samples_u, earlier)

        # chains that started from the samples of the earlier batches
        from_earlier = []
        for i, (cur, chain) in enumerate(zip(born, chains), -nlive):
            if birth[cur] == -np.inf or not (every or 'u_start' in chain):
                continue
            # With parallel chains the start may have been chosen earlier
            loglstar = chain.get('loglstar', birth[cur])
            if loglstar <= logl_min:
                from_earlier.append(cur)
                lookup = earlier_copies
            else:
                # The iteration at which the start was chosen. This is only
                # approximate on a likelihood plateau.
                it = np.searchsorted(logl_died, loglstar, 'right') - 1
                it = np.clip(it, 0, i)
                live = logl_born[:nlive + it] > logl_died[it]
                parent[cur, 1:] = rstate.choice(born[:nlive + it][live],
                                                size=nperm)
                lookup = copies
            if 'u_start' in chain:
                u_start = chain['u_start'].astype(results.samples_u.dtype)
                parent[cur, 0] = lookup[u_start.tobytes()]

        if from_earlier:
            above = logl[earlier] > logl_min
            logvol = _log_volumes(birth[earlier], logl[earlier])
            shape = (len(from_earlier), nperm)
            parent[from_earlier,
                   1:] = _random_starts(earlier[above], logvol[above], nlive,
                                        shape, rstate)
        earlier = np.sort(np.r_[earlier, died])
    return birth, parent


def _ancestors(members, birth, parent, threshold=-np.inf):
    """
    First ancestors of some samples that were born at or below the threshold.
    They were live points at the threshold, or shortly before it if the
    chains are run in parallel. Samples without a parent are independent
    draws and end the search. By default the search goes back to these draws.
    The result has shape (len(members), nrep).
    """
    reps = np.arange(parent.shape[1])
    ancestor = np.tile(members[:, None], len(reps))
    while True:
        cur = np.where(birth[ancestor] > threshold, parent[ancestor, reps], -1)
        if np.all(cur < 0):
            return ancestor
        ancestor = np.where(cur < 0, ancestor, cur)


def _fitted(wsq):
    """
    Factor by which fitting the mean to the same families reduces their
    spread, which is 1 - 1/n for n families of equal weight. The lower limit
    avoids a division by zero for a single family.
    """
    return np.maximum(1 - wsq, 1e-3)[:, None]


def _between(dev, weights, family):
    """
    Spread between the families, for deviations from the mean with shape
    (nsamples, nfeatures) and genealogies with shape (nsamples, nrep).

    Returns the part of the variance that is between the families and the
    variance of the overall mean that it implies, both with shape
    (nrep, nfeatures), and the sum of the squared family weights with shape
    (nrep,).
    """
    weighted = np.ascontiguousarray((weights[:, None] * dev).T)
    between, var_mean, wsq = [], [], []
    for cur_family in family.T:
        wfam = np.bincount(cur_family, weights)
        keep = wfam > 0
        wfam = wfam[keep]
        sums = np.array([np.bincount(cur_family, _)[keep] for _ in weighted])
        between.append(np.sum(sums**2 / wfam, axis=1))
        var_mean.append(np.sum(sums**2, axis=1))
        wsq.append(np.sum(wfam**2))
    wsq = np.array(wsq)
    # the mean was fitted to the same families
    var_mean = np.array(var_mean) / _fitted(wsq)
    return np.array(between), var_mean, wsq


def _normal_scores(values, weights):
    """Map each column to a standard normal through its weighted ranks"""
    scores = np.empty(values.shape)
    for i, column in enumerate(values.T):
        _, inverse = np.unique(column, return_inverse=True)
        wuniq = np.bincount(inverse, weights)
        # equal values share the middle rank
        cdf = np.cumsum(wuniq) - 0.5 * wuniq
        scores[:, i] = special.ndtri(np.clip(cdf, 1e-10, 1 - 1e-10))[inverse]
    # Without rounding errors a constant column is exactly zero, and scores on
    # opposite sides of the median have equal absolute values
    return scores.round(10)


def _features(samples, weights):
    """
    Location and spread of every parameter after rank normalization, relative
    to their means.
    """
    location = _normal_scores(samples, weights)
    spread = _normal_scores(np.abs(location), weights)
    features = np.hstack([location, spread])
    return features - weights @ features


def _get_rhat(excess):
    """The larger of the rhats for the location and the spread"""
    location, spread = np.split(excess, 2, axis=-1)
    return np.sqrt(np.maximum(1 + np.maximum(location, spread), 0))


def _ratio(top, bottom, default=1):
    """Ratio of two arrays, or default for parameters that never vary"""
    bottom = np.broadcast_to(bottom, top.shape)
    return np.divide(top,
                     bottom,
                     out=np.full(top.shape, float(default)),
                     where=bottom > 0)


def _excess(dev, weights, family):
    """
    Compare the actual genealogy, in the first column of family, with the
    random ones in the other columns.

    Returns the squared rhat minus one with shape (nrep, nfeatures) and the
    effective number of families.
    """
    between, _, wsq = _between(dev, weights, family)
    total = weights @ dev**2
    # Under ideal sampling the families still hold a part of the total
    # variance. The variance within them is rescaled to be equal to the total
    # for an average genealogy. The averages include the actual genealogy,
    # because the p-values are only right if all the genealogies are treated
    # in the same way.
    within = _ratio(total - between, total - between.mean(axis=0)) * total
    within = np.maximum(within, 1e-3 * total)
    between = between / _fitted(wsq)
    return _ratio(between - between.mean(axis=0), within, 0), 1 / wsq[0]


def rhat(results, nperm=100, rstate=None):
    r"""
    :math:`\hat{R}` for a nested sampling run with an MCMC sampler.

    Each chain starts from an earlier sample, so the samples form a
    genealogy, which begins with independent draws from the prior. Samples
    that descend from the same draw form a family, and families play the role
    of the chains in the usual :math:`\hat{R}`:

    .. math::
        \hat{R}^2 = 1 + (B - B_0) / W

    where :math:`B` is the posterior variance between the families and
    :math:`W` the variance within them. If the chains forget where they
    started, the genealogy carries no information about the samples, and
    :math:`B` agrees with :math:`B_0`, its average when the start of each
    chain is redrawn at random with the samples fixed.

    In a dynamic run the first live points of a batch descend from the samples
    of the earlier batches, so a batch does not add independent families
    unless it starts from the prior.

    Parameters
    ----------
    results : :class:`~dynesty.results.Results` instance
        Static or dynamic run.
    nperm : int, optional
        Number of random genealogies.
    rstate : `~numpy.random.Generator`, optional
        Random number generator.

    Returns
    -------
    rhat : array with shape (ndim,)
        The larger of the values for the location and for the spread of each
        parameter, after rank normalization. 1 for ideal sampling.
    pvalue : float
        Probability that ideal sampling gives a largest value at least this
        high.
    mean_error : array with shape (ndim,)
        Standard error of the posterior mean of each parameter, estimated from
        the scatter between the families. Unlike the usual estimates it
        includes the correlations between the chains and their starts. It is
        approximate, and tends to be too low if there are few families.
        It is too high for quantities closely tied to the likelihood.
    ess : array with shape (ndim,)
        The corresponding effective sample size, which is the posterior
        variance divided by the square of the error.
    nfamilies : float
        Effective number of families. The other numbers mean little if it is
        below about 5. This happens if the number of live points drawn from
        the prior is not much larger than the information in nats.

    The values are NaN if there are fewer than two families, or no chains, as
    in uniform sampling. Results from older versions do not contain the starts
    of the chains.
    """
    rstate = get_random_generator(rstate)
    birth, parent = _genealogies(results, nperm, rstate)
    nans = np.full(results.samples.shape[1], np.nan)
    undefined = RhatResult(nans, np.nan, nans, nans, np.nan)
    if np.all(parent < 0):
        return undefined
    weights = results.importance_weights()
    keep = np.nonzero(weights > 0)[0]
    weights, samples = weights[keep], results.samples[keep]
    family = _ancestors(keep, birth, parent)
    excess, nfamilies = _excess(_features(samples, weights), weights, family)
    if nfamilies < 2:
        return undefined._replace(nfamilies=nfamilies)
    values = _get_rhat(excess)
    largest = values.max(axis=1)
    # exactly zero for a constant parameter
    dev = samples - samples[np.argmax(weights)]
    dev -= weights @ dev
    var_mean = _between(dev, weights, family[:, :1])[1][0]
    return RhatResult(rhat=values[0],
                      pvalue=np.mean(largest >= largest[0]),
                      mean_error=np.sqrt(var_mean),
                      ess=_ratio(weights @ dev**2, var_mean, np.inf),
                      nfamilies=nfamilies)


def rhat_profile(results, lookback=1, nperm=100, rstate=None):
    r"""
    :math:`\hat{R}` of the live points at a series of likelihood thresholds
    throughout a static or dynamic run. This shows where the sampling went
    wrong. It does not need many families to survive until the end of the run.
    It can also be applied to a run in progress, if the results contain the
    current live points and the first batch of a dynamic run is finished.

    The definition is the same as in :func:`rhat`. The samples are now all the
    live points at a threshold, from every batch that covers it, with equal
    weights. The families are defined by the ancestors that were live points
    when the prior volume was larger by a factor of :math:`e^{lookback}`.

    Parameters
    ----------
    results : :class:`~dynesty.results.Results` instance
        Static or dynamic run.
    lookback : float, optional
        Change in ln(prior volume) over which the chains should forget their
        starts. This is also the distance between the thresholds.
    nperm : int, optional
        Number of random genealogies.
    rstate : `~numpy.random.Generator`, optional
        Random number generator.

    Returns
    -------
    logvol : array with shape (nthreshold,)
        ln(prior volume) at the thresholds. Thresholds before the first
        chains are left out.
    nlive : array with shape (nthreshold,)
        Number of live points.
    rhat : array with shape (nthreshold, ndim)
        Larger of the values for the location and for the spread of each
        parameter.
    pvalue : array with shape (nthreshold,)
        Probability that ideal sampling gives a deviation at least this large
        in any parameter.
    nfamilies : array with shape (nthreshold,)
        Effective number of families.
    global_pvalue : float
        The same probability for the largest deviation at any threshold.
    """
    rstate = get_random_generator(rstate)
    logl = results.logl
    birth, parent = _genealogies(results, nperm, rstate)
    shrinkage = _get_logvol_init(results) - results.logvol
    # without new points the live points only run out
    last = shrinkage[max(np.searchsorted(logl, birth.max(), 'right') - 1, 0)]
    ret = []
    for cur in np.r_[np.arange(lookback, last, lookback), last]:
        start, end = np.searchsorted(shrinkage, [cur - lookback, cur])
        threshold = logl[start - 1] if start > 0 else -np.inf
        live = np.nonzero((birth <= logl[end]) & (logl > logl[end]))[0]
        weights = np.full(len(live), 1 / len(live))
        family = _ancestors(live, birth, parent, threshold)
        if np.all(family[:, 0] == live) or len(live) < 2:
            continue
        excess, nfamilies = _excess(_features(results.samples[live], weights),
                                    weights, family)
        # In units of the scatter for ideal sampling, which makes thresholds
        # with different numbers of live points comparable
        score = _ratio(excess - excess.mean(axis=0), excess.std(axis=0),
                       0).max(axis=1)
        ret.append((results.logvol[end], len(live), _get_rhat(excess[0]),
                    np.mean(score >= score[0]), nfamilies, score))
    if not ret:
        raise ValueError('There are no chains, as in uniform sampling, or '
                         'the results are from an older version or a custom '
                         'sampler that did not save where the chains '
                         'started.')
    *columns, score = map(np.array, zip(*ret))
    score = score.max(axis=0)
    return RhatProfile(*columns, np.mean(score >= score[0]))


def rhat_runs(results_list, nperm=100, rstate=None):
    r"""
    :math:`\hat{R}` with independent runs as the chains. It works for
    every sampler, and it can show that some of the runs missed a mode.

    The definition is the same as in :func:`rhat`, where :math:`B` is now the
    variance between the posterior means of the runs and :math:`B_0` its
    expected value for ideal sampling, computed from random genealogies.

    Parameters
    ----------
    results_list : list of :class:`~dynesty.results.Results` instances
        At least two independent runs, static or dynamic.
    nperm : int, optional
        Number of random genealogies.
    rstate : `~numpy.random.Generator`, optional
        Random number generator.

    Returns
    -------
    rhat : array with shape (ndim,)
        The larger of the values for the location and for the spread of each
        parameter, after rank normalization. 1 for ideal sampling.
    """
    if len(results_list) < 2:
        raise ValueError('At least two runs are needed.')
    rstate = get_random_generator(rstate)
    weights = [_.importance_weights() for _ in results_list]
    dev = _features(np.concatenate([_.samples for _ in results_list]),
                    np.concatenate(weights) / len(weights))
    dev = np.split(dev, np.cumsum([len(_) for _ in weights])[:-1])
    means, within, expected = [], [], []
    for res, cur_dev, wt in zip(results_list, dev, weights):
        birth, parent = _genealogies(res, nperm, rstate, every=True)
        family = _ancestors(np.arange(len(birth)), birth, parent[:, 1:])
        means.append(wt @ cur_dev)
        cur_dev = cur_dev - means[-1]
        within.append(wt @ cur_dev**2)
        expected.append(_between(cur_dev, wt, family)[1].mean(axis=0))
    excess = np.var(means, axis=0, ddof=1) - np.mean(expected, axis=0)
    excess = _ratio(excess, np.mean(within, axis=0), 0)
    return _get_rhat(excess)
