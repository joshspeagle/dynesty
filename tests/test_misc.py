import numpy as np
import pytest
import dynesty
import pickle
import os
from scipy import linalg
import dynesty.utils as dyutil
from multiprocessing import Pool
import itertools
from utils import get_rstate, get_printing, NullContextManager
"""
Run a series of basic tests changing various things like
maxcall options and potentially other things
"""

printing = get_printing()

nlive = 100

size = 10  # box size


def loglike(x):
    return -0.5 * np.sum(x**2)


def loglike_inf(x):
    r2 = np.sum(x**2)
    if r2 > size * size or np.abs(x[0]) < 0.1:
        return -np.inf
    return -0.5 * r2


class MyException(Exception):
    pass


def loglike_exc(x):
    r2 = np.sum(x**2)
    if r2 < 0.1:
        raise MyException('ooops')
    return -0.5 * r2


def prior_transform(x):
    return (2 * x - 1) * size


def test_maxcall():
    # test of maxcall functionality
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    rstate=rstate)
    sampler.run_nested(dlogz=1, maxcall=1000, print_progress=printing)

    sampler = dynesty.DynamicNestedSampler(loglike,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    sampler.run_nested(dlogz_init=1, maxcall=1000, print_progress=printing)


@pytest.mark.parametrize('dynamic', [True, False])
@pytest.mark.parametrize('with_pool', [True, False])
def test_pickle(dynamic, with_pool):
    # test of pickling functionality
    ndim = 2
    rstate = get_rstate()

    with (NullContextManager() if not with_pool else Pool(2)) as pool:
        if with_pool:
            kw = dict(pool=pool, queue_size=100)
        else:
            kw = {}

        if dynamic:
            sampler = dynesty.DynamicNestedSampler(loglike,
                                                   prior_transform,
                                                   ndim,
                                                   nlive=nlive,
                                                   rstate=rstate,
                                                   **kw)
        else:
            sampler = dynesty.NestedSampler(loglike,
                                            prior_transform,
                                            ndim,
                                            nlive=nlive,
                                            rstate=rstate,
                                            **kw)
        sampler.run_nested(print_progress=printing, maxiter=100)
        # i do it twice as there were issues previously
        # with incorrect pool restoring
        S = pickle.dumps(sampler)
        sampler = pickle.loads(S)
        S = pickle.dumps(sampler)
        sampler = pickle.loads(S)
        sampler.run_nested(print_progress=printing, maxiter=100)


def test_inf():
    # Test of logl that returns -inf
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike_inf,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing)

    sampler = dynesty.DynamicNestedSampler(loglike_inf,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    sampler.run_nested(dlogz_init=1, print_progress=printing)


def test_unravel():
    # test unravel_run
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing)
    dyutil.unravel_run(sampler.results)

    sampler = dynesty.DynamicNestedSampler(loglike,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    sampler.run_nested(dlogz_init=1, maxcall=1000, print_progress=printing)
    dyutil.unravel_run(sampler.results)
    logps = sampler.results.logl
    dyutil.reweight_run(sampler.results, logps / 4.)


@pytest.mark.parametrize('dyn,ndim', itertools.product([False, True], [2, 5]))
def test_reweight(dyn, ndim):
    # test reweight_run
    rstate = get_rstate()

    class Lclass:

        def __init__(self, s, ndim, width):
            self.s = s
            self.ndim = ndim
            self.norm = -self.ndim * np.log(self.s) - self.ndim / 2. * np.log(
                2 * np.pi) + self.ndim * np.log(2 * width)

        def __call__(self, x):
            x = np.atleast_2d(x)
            ret = self.norm - 0.5 * np.sum((x / self.s)**2, axis=1)
            return np.squeeze(ret)

    class TClass:

        def __init__(self, s):
            self.s = s

        def __call__(self, x):
            return (2 * x - 1) * self.s

    width = 10
    L1 = Lclass(0.1, ndim, width)
    L05 = Lclass(0.05, ndim, width)
    Transf = TClass(width)
    if dyn:
        samp = dynesty.NestedSampler
    else:
        samp = dynesty.DynamicNestedSampler
    sampler = samp(L1, Transf, ndim, rstate=rstate)
    sampler.run_nested(print_progress=printing)
    res0 = sampler.results
    res1 = dyutil.reweight_run(res0, L05(res0['samples']))
    assert np.abs(res1['logz'][-1] -
                  res0['logz'][-1]) < 3 * res1['logzerr'][-1]


def test_jitter_information():
    # test that jitter_run recomputes the information
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing)
    res0 = sampler.results
    res1 = dyutil.jitter_run(res0, rstate=rstate)
    info = dyutil.compute_integrals(logl=res1['logl'],
                                    logvol=res1['logvol'],
                                    logvol_init=res1['logvol_init'])[3]
    assert not np.allclose(res1['information'], res0['information'])
    assert np.allclose(res1['information'], info)


def test_reweight_information():
    # test that reweight_run computes the information
    # of the reweighted posterior
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=500,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing)
    res0 = sampler.results
    # reweight the unit gaussian to a gaussian with sigma=s
    s = 0.5
    logl_new = -0.5 * np.sum((res0['samples'] / s)**2, axis=1)
    res1 = dyutil.reweight_run(res0, logl_new)
    # information of the gaussian with respect to the uniform prior
    info_true = ndim * (np.log(2 * size / s / np.sqrt(2 * np.pi)) - 0.5)
    assert np.abs(res1['information'][-1] - info_true) < 0.3
    # reweighting with the same likelihood changes nothing
    res2 = dyutil.reweight_run(res0, res0['logl'])
    assert np.allclose(res2['information'], res0['information'])
    assert np.allclose(res2['logzerr'], res0['logzerr'])


def test_livepoints():
    # Test the providing of initial live-points to the sampler
    ndim = 2
    rstate = get_rstate()
    live_u = rstate.uniform(size=(nlive, ndim))
    live_v = np.array([prior_transform(_) for _ in live_u])
    live_logl = np.array([loglike(_) for _ in live_v])
    live_points = [live_u, live_v, live_logl]
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    live_points=live_points,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing)
    dyutil.unravel_run(sampler.results)


def test_first_update():
    # Test that first_update works
    ndim = 10
    bigres = {}
    nlive = 50
    rstate0 = get_rstate()

    for i in range(3):
        rstate = np.random.default_rng(rstate0)
        # make sure identical rstate
        if i == 0:
            first_update = None
        elif i == 1:
            first_update = dict(min_eff=40)
        elif i == 2:
            first_update = dict(min_ncall=40)
        sampler = dynesty.NestedSampler(loglike,
                                        prior_transform,
                                        ndim,
                                        nlive=nlive,
                                        update_interval=100,
                                        first_update=first_update,
                                        rstate=rstate)
        sampler.run_nested(print_progress=printing)
        res = sampler.results
        bigres[i] = len(res.bound)
    assert (bigres[1] > bigres[0])
    assert (bigres[2] > bigres[0])

    sampler.run_nested(print_progress=printing)


def test_exc():
    # Test of exceptions that the exception is reraised
    ndim = 2
    rstate = get_rstate()
    with pytest.raises(MyException):
        sampler = dynesty.NestedSampler(loglike_exc,
                                        prior_transform,
                                        ndim,
                                        nlive=nlive,
                                        rstate=rstate)
        sampler.run_nested(print_progress=printing)


def test_neff():
    # test of neff functionality
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.DynamicNestedSampler(loglike,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    assert sampler.n_effective == 0
    sampler.run_nested(dlogz_init=1, n_effective=1000, print_progress=printing)
    assert sampler.n_effective > 1000
    sampler = dynesty.DynamicNestedSampler(loglike,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    sampler.run_nested(dlogz_init=1,
                       n_effective=10000,
                       print_progress=printing)
    assert sampler.n_effective > 10000


def test_stop_nmc():
    # test stopping relying in n_mc
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.DynamicNestedSampler(loglike,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    sampler.run_nested(dlogz_init=1,
                       n_effective=None,
                       stop_kwargs=dict(n_mc=25),
                       print_progress=printing)


@pytest.mark.parametrize('dyn', [False, True])
def test_results(dyn):
    # test of various results interfaces functionality
    ndim = 2
    rstate = get_rstate()
    if dyn:
        sampler = dynesty.DynamicNestedSampler(loglike,
                                               prior_transform,
                                               ndim,
                                               nlive=nlive,
                                               rstate=rstate)
    else:
        sampler = dynesty.NestedSampler(loglike,
                                        prior_transform,
                                        ndim,
                                        nlive=nlive,
                                        rstate=rstate)
    sampler.run_nested(print_progress=printing)
    res = sampler.results
    for k in res.keys():
        pass
    for k, v in res.items():
        pass
    for k, v in res.asdict().items():
        pass
    print(res)
    print(str(res))
    print('logl' in res)
    # check attributes
    assert np.all(res.logz == res['logz'])
    assert np.all(res.logzerr == res['logzerr'])
    res1 = res.copy()
    del res1
    # check it's pickleable
    S = pickle.dumps(res)
    res = pickle.loads(S)


@pytest.mark.parametrize('ndim', [2, 10])
def test_deterministic(ndim):
    # test we are deterministic

    results = []
    for i in range(2):
        rstate = get_rstate()

        sampler = dynesty.DynamicNestedSampler(loglike,
                                               prior_transform,
                                               ndim,
                                               nlive=nlive,
                                               rstate=rstate)
        sampler.run_nested(print_progress=printing)
        res = sampler.results
        results.append(res)

    for k in results[0].keys():
        if k in ['blob', 'proposal_stats']:
            continue
        val0 = results[0][k]
        val1 = results[1][k]
        if (isinstance(val0, int) or isinstance(val0, float)
                or isinstance(val0, np.ndarray)):
            assert np.allclose(val0, val1)


@pytest.mark.parametrize('dyn', [False, True])
def test_update_interval(dyn):
    # test that we can set update_interval
    ndim = 2
    bigres = {}
    if dyn:
        CL = dynesty.DynamicNestedSampler
        options = {'maxbatch': 0}
        # reason to not do any batches is
        # because unfortunately the .bound attribute in batch sampling
        # is only the bound of the batch
    else:
        CL = dynesty.NestedSampler
        options = {}
    for i in range(3):
        rstate = get_rstate()
        if i == 0:
            update_interval = None
        elif i == 1:
            update_interval = int(.5 * nlive)
        elif i == 2:
            update_interval = .5
        sampler = CL(loglike,
                     prior_transform,
                     ndim,
                     nlive=nlive,
                     rstate=rstate,
                     update_interval=update_interval)
        sampler.run_nested(print_progress=printing, **options)

        bigres[i] = len(sampler.results.bound)
    assert (bigres[1] > bigres[0])
    assert (bigres[1] == bigres[2])


@pytest.mark.parametrize('bound', ['multi', 'single', 'balls'])
def test_saved_bounds_distinct(bound):
    # the saved bounds must be snapshots of the bound at each update,
    # not references to the one live bound object (which is mutated in
    # place), otherwise every saved bound describes the final state
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    bound=bound,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing)
    res = sampler.results
    bounds = res['bound']
    assert len(bounds) == sampler.nbound
    assert len(bounds) > 3
    assert len(set(map(id, sampler.bound_list))) == len(bounds)
    logvols = np.array([b.logvol for b in bounds[1:]])
    # each saved bound is a different snapshot and the bounds shrink
    # over the run (not strictly monotonically because of bootstrapping)
    assert len(np.unique(logvols)) == len(logvols)
    assert logvols[-1] < logvols[0] - 1

    # rewind the live points to a mid-run iteration (as boundplot does)
    # and check they lie inside the bound recorded for that iteration
    nlive_ = res['nlive']
    niter = res['niter']
    assert len(res['samples']) - niter == nlive_
    samples = res['samples_u']
    samples_id = res['samples_id']
    live_u = np.empty((nlive_, ndim))
    live_u[samples_id[-nlive_:]] = samples[-nlive_:]
    # pick an iteration that used the first (largest) non-unit-cube bound
    bound_iter = res['bound_iter']
    it = int(np.nonzero(bound_iter == 1)[0].mean())
    for i in range(1, niter - it + 1):
        r = -(nlive_ + i)
        live_u[samples_id[r]] = samples[r]
    bnd = bounds[bound_iter[it]]
    inside = np.array([bnd.contains(u) for u in live_u])
    assert inside.mean() > 0.9


@pytest.mark.parametrize('add_live', [True, False])
def test_saved_bounds_samples_static(add_live):
    # every sample of a static run must record the index of the bound
    # it was proposed from (samples_bound), and that index must be valid
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike,
                                    prior_transform,
                                    ndim,
                                    nlive=nlive,
                                    rstate=rstate)
    sampler.run_nested(print_progress=printing, add_live=add_live)
    res = sampler.results
    nsamps = len(res['samples'])
    samples_bound = res['samples_bound']
    bound_iter = res['bound_iter']
    assert len(samples_bound) == nsamps
    assert len(bound_iter) == nsamps
    assert np.all((samples_bound >= 0)
                  & (samples_bound < len(res['bound'])))
    # a point is proposed from a bound before it dies
    assert np.all(samples_bound <= bound_iter)
    # both the unit cube and the later bounds were used
    assert np.any(samples_bound == 0)
    assert np.any(samples_bound > 0)


def test_saved_bounds_dynamic():
    # bounds from the base run and from every batch must all be kept
    # and the bound indices of the samples must point into that
    # combined list
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.DynamicNestedSampler(loglike,
                                           prior_transform,
                                           ndim,
                                           nlive=nlive,
                                           rstate=rstate)
    sampler.run_nested(print_progress=printing, maxbatch=0)
    base_logvols = [b.logvol for b in sampler.results['bound']]
    nbase = len(base_logvols)
    assert nbase > 3

    # batch 1 starts above the likelihood at which the base run switched
    # from the unit cube to a proper bound, so its points are drawn from
    # a bound built from the base run; batch 2 starts from the prior
    logl = sampler.results['logl']
    logl_first = sampler.sampler.logl_first_update
    lmin = max(np.percentile(logl, 60), np.nextafter(logl_first, np.inf))
    offsets = []
    for lb in [(lmin, np.percentile(logl, 95)), (-np.inf, np.median(logl))]:
        offsets.append(len(sampler.bound_list))
        sampler.add_batch(nlive=nlive,
                          mode='manual',
                          logl_bounds=lb,
                          print_progress=printing)
    offsets.append(len(sampler.bound_list))
    res = sampler.results
    bounds = res['bound']
    bound_iter = res['bound_iter']
    samples_bound = res['samples_bound']
    batch = res['samples_batch']

    # the base run bounds are untouched by the batches
    assert offsets[0] == nbase
    assert [b.logvol for b in bounds[:nbase]] == base_logvols
    assert len(bounds) == offsets[-1]
    assert len(bounds) > nbase + 2

    # every index is valid and points into the bounds of its own batch
    for arr in [bound_iter, samples_bound]:
        assert np.all((arr >= 0) & (arr < len(bounds)))
        assert np.all(arr[batch == 0] < nbase)
        for i in range(2):
            sel = batch == i + 1
            assert sel.sum() > 0
            assert np.all((arr[sel] >= offsets[i]) & (arr[sel] < offsets[i + 1]))
    # batch 1 never sampled from the unit cube (its initial live points
    # included), batch 2 started from it
    assert np.all(samples_bound[batch == 1] > offsets[0])
    assert np.all(bound_iter[batch == 1] > offsets[0])
    assert np.any(samples_bound[batch == 2] == offsets[1])

    # rewind the live points of batch 1 to one of its iterations
    # (as boundplot does) and check they are inside the recorded bound
    bsel = batch == 1
    nbatch = res['batch_nlive'][1]
    niter_eff = bsel.sum() - nbatch
    samples = res['samples_u'][bsel]
    samples_id = res['samples_id'][bsel]
    samples_id = samples_id - samples_id.min()
    live_u = np.empty((nbatch, ndim))
    live_u[samples_id[-nbatch:]] = samples[-nbatch:]
    it = int(np.nonzero(bsel)[0][niter_eff // 2])
    it_eff = bsel[:it + 1].sum()
    for i in range(1, niter_eff - it_eff + 1):
        r = -(nbatch + i)
        live_u[samples_id[r]] = samples[r]
    bnd = bounds[bound_iter[it]]
    inside = np.array([bnd.contains(u) for u in live_u])
    assert inside.mean() > 0.9


@pytest.mark.parametrize('where', ['static', 'run', 'batch'])
def test_saved_bounds_disabled(where):
    # if the bounds of any part of a run are not saved, the bound indices
    # of the samples cannot be interpreted, so no bound information must
    # be returned in the results. The proposal scales must still be there
    ndim = 2
    rstate = get_rstate()
    if where == 'static':
        sampler = dynesty.NestedSampler(loglike,
                                        prior_transform,
                                        ndim,
                                        nlive=nlive,
                                        rstate=rstate)
        sampler.run_nested(print_progress=printing, save_bounds=False)
    else:
        sampler = dynesty.DynamicNestedSampler(loglike,
                                               prior_transform,
                                               ndim,
                                               nlive=nlive,
                                               rstate=rstate)
    if where == 'run':
        sampler.run_nested(print_progress=printing,
                           maxbatch=2,
                           save_bounds=False)
    elif where == 'batch':
        sampler.run_nested(print_progress=printing, maxbatch=1)
        assert 'bound' in sampler.results.keys()
        sampler.add_batch(nlive=nlive,
                          save_bounds=False,
                          print_progress=printing)
    res = sampler.results
    if where != 'static':
        assert res['samples_batch'].max() > 0
    for k in ['bound', 'bound_iter', 'samples_bound']:
        assert k not in res.keys()
    assert len(res['scale']) == len(res['samples'])


def prior_transform_large_logl(u):
    scale = 10
    v = scale * (2 * u - 1)
    return v


def loglike_large_logl(v):
    logp = np.sum(-0.5 * v**2)
    if v[0] < 0:
        logp = -1e300
    return logp


def test_large_logl():
    # This is to test that the logzerr calculation is all right
    # if there are very large (negative) logl vaues
    # See bug #360
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike_large_logl,
                                    prior_transform_large_logl,
                                    ndim,
                                    sample='rslice',
                                    nlive=200,
                                    rstate=rstate)

    sampler.run_nested(print_progress=printing)
    res = sampler.results

    assert res.logzerr[-1] < 1


def test_norstate():
    # test it can work without rstate
    ndim = 2
    dynesty.NestedSampler(loglike, prior_transform, ndim, nlive=nlive)

    dynesty.DynamicNestedSampler(loglike, prior_transform, ndim, nlive=nlive)


def prior_transform_tuple(u):
    # test we can return tuples
    return u[0], u[1]


def loglike_transform_tuple(v):
    logp = np.sum(-0.5 * v**2)
    return logp


def test_transform_tuple():
    # This is to test that the logzerr calculation is all right
    # if there are very large (negative) logl vaues
    # See bug #360
    ndim = 2
    rstate = get_rstate()
    sampler = dynesty.NestedSampler(loglike_large_logl,
                                    prior_transform_large_logl,
                                    ndim,
                                    rstate=rstate)

    sampler.run_nested(print_progress=printing, maxiter=50)


class Like2:

    def __init__(self):
        self.ndim = 2
        self.C2 = np.identity(self.ndim)
        self.Cinv2 = linalg.inv(self.C2)
        self.lnorm2 = -0.5 * (np.log(2 * np.pi) * self.ndim +
                              np.log(linalg.det(self.C2)))
        self.ncall = 0

    def loglikelihood(self, x):
        self.ncall += 1
        """Multivariate normal log-likelihood."""
        return -0.5 * np.dot(x, np.dot(self.Cinv2, x)) + self.lnorm2

    # prior transform
    def prior_transform(self, u):
        return 10. * (2. * u - 1.)


def test_maxiter_batch():
    """
    This tests the situation when maxiter runs out before the batch has
    time to start
    See #392
    """
    maxiter0 = 10000

    L = Like2()
    nlive = 50
    for i in range(2):
        if i == 0:
            maxiter = maxiter0

        rstate = get_rstate()
        dsampler2 = dynesty.DynamicNestedSampler(L.loglikelihood,
                                                 L.prior_transform,
                                                 nlive=nlive,
                                                 ndim=L.ndim,
                                                 bound='single',
                                                 sample='unif',
                                                 rstate=rstate)

        dsampler2.run_nested(maxiter=maxiter,
                             use_stop=False,
                             print_progress=printing)
        dres2 = dsampler2.results
        if i == 0:
            # I am finding the the first iteration with the batch
            # [-inf, something]. Then I'm setting maxiter to be just above
            # that iteration
            b1 = np.where(~np.isfinite(dres2.batch_logl_bounds[:, 0]))[0][1]
            maxiter = np.min(
                np.array(dsampler2.saved_run['it'])[
                    dsampler2.saved_run['batch'] == b1]) + nlive // 2


def test_performance_batch():
    """
    This tests the situation when maxiter runs out before the batch has
    time to start
    See #415
    """

    L = Like2()
    nlive = 50
    rstate = get_rstate()
    dsampler2 = dynesty.DynamicNestedSampler(L.loglikelihood,
                                             L.prior_transform,
                                             nlive=nlive,
                                             ndim=L.ndim,
                                             bound='single',
                                             sample='unif',
                                             rstate=rstate)

    dsampler2.run_nested(maxbatch=0, print_progress=printing)
    dts = []
    for i in range(20):
        t1 = dsampler2.ncall
        dsampler2.add_batch(nlive=nlive, mode='full')
        t2 = dsampler2.ncall
        dts.append(t2 - t1)
    assert (max(dts) / min(dts) < 2)


def test_nlivemismatch_batch():
    """
    I'm testing the case where the batch has more points than the base run
    and the case where there are way more live points in the batch comparing
    to the number of base live-points above the logl boundary
    """

    L = Like2()
    nlive1 = 50
    nlive2 = 1000
    for i in range(2):
        rstate = get_rstate()
        dsampler2 = dynesty.DynamicNestedSampler(L.loglikelihood,
                                                 L.prior_transform,
                                                 nlive=nlive1,
                                                 ndim=L.ndim,
                                                 bound='single',
                                                 sample='unif',
                                                 rstate=rstate)

        dsampler2.run_nested(maxbatch=0, print_progress=printing)
        if i == 0:
            dsampler2.add_batch(nlive=nlive2, mode='full')
        elif i == 1:
            dsampler2.add_batch(nlive=nlive2,
                                mode='manual',
                                logl_bounds=[
                                    dsampler2.results.logl[-5],
                                    dsampler2.results.logl[-1]
                                ])


def test_verify_batch():
    """
    These are some of the checks of dynamic runs
    to validate the results
    TODO I need to add more checks
    """

    L = Like2()
    nlive = 50
    dnss = []
    for i in range(2):
        if i == 0:
            maxbatch = 0
        else:
            maxbatch = 1

        rstate = get_rstate()
        dsampler = dynesty.DynamicNestedSampler(L.loglikelihood,
                                                L.prior_transform,
                                                nlive=nlive,
                                                ndim=L.ndim,
                                                bound='single',
                                                sample='unif',
                                                rstate=rstate)

        dsampler.run_nested(maxbatch=maxbatch, print_progress=printing)
        dnss.append(dsampler)

    d0, d1 = dnss
    assert d1.results['samples_batch'].max() == 1
    # check we record batches correctly

    assert d1.results['samples_it'][d1.results['samples_batch'] ==
                                    1].min() > d0.results['samples_it'].max()
    # checke that the iterations are set correctly
    assert d1.ncall > d0.ncall
    assert len(d1.results.batch_logl_bounds) > len(
        d0.results.batch_logl_bounds)


@pytest.mark.parametrize('dynamic', [False, True])
def test_ncall(dynamic):
    """
    This is the test that the ncall is matching the actual number of f-n
    evaluations
    """

    L = Like2()
    nlive = 50
    rstate = get_rstate()
    if dynamic:
        samp = dynesty.DynamicNestedSampler(L.loglikelihood,
                                            L.prior_transform,
                                            nlive=nlive,
                                            ndim=L.ndim,
                                            bound='single',
                                            sample='unif',
                                            rstate=rstate)
        samp.run_nested(maxbatch=1, print_progress=printing)
    else:
        samp = dynesty.NestedSampler(L.loglikelihood,
                                     L.prior_transform,
                                     nlive=nlive,
                                     ndim=L.ndim,
                                     bound='single',
                                     sample='unif',
                                     rstate=rstate)
        samp.run_nested(print_progress=printing)

    assert samp.ncall == L.ncall


@pytest.mark.parametrize('bounds', [[-10, -9], [-2, -1], [-1, 0]])
def test_merge(bounds):
    # test that if we merge two runs
    # where one run has a really narrow batch with a lot of points
    ndim = 2
    rstate = get_rstate()
    sampler1 = dynesty.DynamicNestedSampler(loglike,
                                            prior_transform,
                                            ndim,
                                            nlive=nlive,
                                            rstate=rstate)
    sampler1.run_nested(maxbatch=0, nlive_init=50, print_progress=printing)
    sampler2 = dynesty.DynamicNestedSampler(loglike,
                                            prior_transform,
                                            ndim,
                                            nlive=nlive,
                                            rstate=rstate)
    sampler2.run_nested(maxbatch=0, nlive_init=51, print_progress=printing)
    sampler2.add_batch(mode='manual', logl_bounds=bounds, nlive=1000)
    xres = dyutil.merge_runs([sampler1.results, sampler2.results])
    stds = xres.samples_equal().std(axis=0)
    assert np.all(np.abs(stds - 1) < 0.1)


def test_quantile():
    rstate = get_rstate()
    with pytest.raises(Exception):
        dyutil.quantile(rstate.normal(size=10), -1)
    with pytest.raises(Exception):
        dyutil.quantile(rstate.normal(size=10), 1.1)
    dyutil.quantile(rstate.normal(size=10), 0.5)
    whts = np.ones(10)
    dyutil.quantile(rstate.normal(size=10), 0.5, weights=whts)
    with pytest.raises(Exception):
        dyutil.quantile(rstate.normal(size=10), 0.5, weights=np.ones(9))
    with pytest.raises(ValueError):
        dyutil.quantile(rstate.normal(size=3), 0.5, weights=np.zeros(3))
    with pytest.raises(ValueError):
        dyutil.quantile(rstate.normal(size=3), 0.5, weights=[1., -1, 1])
    with pytest.raises(ValueError):
        dyutil.quantile(rstate.normal(size=3), 0.5, weights=[1., np.inf, 1])


def test_quantile_weighted():
    # weighted Hazen (Hyndman & Fan 1996 Type 5) quantiles
    rstate = get_rstate()
    qs = np.array([0, 0.025, 0.16, 0.35, 0.5, 0.84, 0.975, 1])
    n = 17
    x = rstate.normal(size=n)
    # equal weights give the Hazen estimator, i.e.
    # np.percentile(x, 100 * qs, method='hazen')
    hazen = np.interp(qs, (np.arange(n) + 0.5) / n, np.sort(x))
    assert np.allclose(dyutil.quantile(x, qs, weights=np.ones(n) * 3), hazen)
    # no weights is the same as equal weights
    assert np.allclose(dyutil.quantile(x, qs), hazen)
    # integer weights are accepted
    assert np.allclose(dyutil.quantile(x, qs, weights=np.ones(n, dtype=int)),
                       hazen)
    # sample positions in the weighted CDF are 1/6, 7/18, 1/2, 7/9
    # (the zero-weight sample is dropped)
    assert np.isclose(
        dyutil.quantile([1, 2, 3, 4, 5], 0.5,
                        weights=[0.3, 0.1, 0, 0.1, 0.4])[0], 4)
    w = rstate.exponential(size=n)
    res = dyutil.quantile(x, qs, weights=w)
    # result does not depend on the weight normalization
    assert np.allclose(dyutil.quantile(x, qs, weights=w * 1e-300), res)
    # the estimator is symmetric under x -> -x, q -> 1-q
    assert np.allclose(dyutil.quantile(-x, 1 - qs, weights=w), -np.array(res))
    # zero-weight samples are ignored
    x2 = np.concatenate((x, [-100, 100]))
    w2 = np.concatenate((w, [0, 0]))
    assert np.allclose(dyutil.quantile(x2, qs, weights=w2), res)
    # weights of the extreme samples are taken into account
    assert dyutil.quantile([0, 1], 0.5, weights=[1, 1000])[0] > 0.99
    assert dyutil.quantile([0, 1], 0.5, weights=[1000, 1])[0] < 0.01
    # the extreme quantiles are the extreme samples with non-zero weight
    assert np.allclose(dyutil.quantile(x2, [0, 1], weights=w2),
                       [x.min(), x.max()])
    # single sample
    assert np.allclose(dyutil.quantile([3.], qs, weights=[2.]), 3)


class Like3:

    def __init__(self):
        self.ndim = 2
        s1 = 1e-3
        self.C1 = np.diag([s1**2, 1])
        self.C2 = np.diag([1, s1**2])
        self.cen1 = np.r_[-5, 0]
        self.cen2 = np.r_[0, 5]

        self.Cinv1 = linalg.inv(self.C1)
        self.Cinv2 = linalg.inv(self.C2)
        self.lnorm1 = -0.5 * (np.log(2 * np.pi) * self.ndim +
                              np.log(linalg.det(self.C1)))
        self.lnorm2 = -0.5 * (np.log(2 * np.pi) * self.ndim +
                              np.log(linalg.det(self.C2)))

    def loglikelihood(self, x):
        """Multivariate normal log-likelihood."""
        return np.logaddexp(
            -0.5 * np.dot(x - self.cen1, np.dot(self.Cinv1, x - self.cen1)) +
            self.lnorm1,
            -0.5 * np.dot(x - self.cen2, np.dot(self.Cinv2, x - self.cen2)) +
            self.lnorm2)

    # prior transform
    def prior_transform(self, u):
        return 10. * (2. * u - 1.)


def test_doubling_slice():
    """
    This is to test that the slice sampling can indeed switch to
    doubling mode
    """

    L = Like3()
    nlive = 100
    rstate = get_rstate()
    samp = dynesty.NestedSampler(L.loglikelihood,
                                 L.prior_transform,
                                 nlive=nlive,
                                 ndim=L.ndim,
                                 bound='multi',
                                 sample='rslice',
                                 rstate=rstate)
    samp.run_nested(print_progress=printing)


def test_sampling_history_completeness():
    """Test that evaluation history length equals ncalls when enabled."""
    import tempfile
    import h5py

    ndim = 2
    rstate = get_rstate()

    # Create temporary file for history
    with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp:
        history_filename = tmp.name

    try:
        # Run sampler with sampling history enabled
        sampler = dynesty.NestedSampler(
            loglike,
            prior_transform,
            ndim,
            nlive=50,  # Small nlive for quick test
            save_evaluation_history=True,
            history_filename=history_filename,
            rstate=rstate)

        sampler.run_nested(dlogz=0.1, print_progress=printing, maxiter=500)

        # Check that history file was created and contains expected data
        assert os.path.exists(history_filename), "History file was not created"

        # Read the history file and verify completeness
        with h5py.File(history_filename, 'r') as f:
            # Check that evaluation history datasets exist
            assert 'evaluation_u' in f, "sampling_u dataset not found in history file"
            assert 'evaluation_v' in f, "sampling_v dataset not found in history file"
            assert 'evaluation_logl' in f, "sampling_logl dataset not found in history file"

            # Check that sampling_accepted is not present (removed per requirements)
            assert 'sampling_accepted' not in f, "sampling_accepted should not be present in history file"

            # Get the length of evaluation history
            evaluation_history_length = len(f['evaluation_logl'])

            # The evaluation history should contain all likelihood evaluations (including initial live points)
            ncalls = sampler.ncall

            # Verify completeness: evaluation history length should equal total ncalls
            assert evaluation_history_length == ncalls, \
                f"Evaluation history incomplete: {evaluation_history_length} entries but {ncalls} likelihood calls"

            # Additional checks: all arrays should have same length
            assert len(
                f['evaluation_u']
            ) == evaluation_history_length, "sampling_u length mismatch"
            assert len(
                f['evaluation_v']
            ) == evaluation_history_length, "sampling_v length mismatch"

            # Check data integrity: no NaN values
            assert not np.any(np.isnan(
                f['evaluation_logl'][:])), "sampling_logl contains NaN values"
            assert not np.any(np.isnan(
                f['evaluation_u'][:])), "sampling_u contains NaN values"
            assert not np.any(np.isnan(
                f['evaluation_v'][:])), "sampling_v contains NaN values"

    finally:
        # Clean up temporary file
        try:
            os.unlink(history_filename)
        except FileNotFoundError:
            pass


def test_dynamic_sampling_history_completeness():
    """Test that evaluation history length equals ncalls when enabled for dynamic sampler."""
    import tempfile
    import h5py

    ndim = 2
    rstate = get_rstate()

    # Create temporary file for history
    with tempfile.NamedTemporaryFile(suffix='.h5', delete=False) as tmp:
        history_filename = tmp.name

    try:
        # Run dynamic sampler with sampling history enabled
        sampler = dynesty.DynamicNestedSampler(
            loglike,
            prior_transform,
            ndim,
            save_evaluation_history=True,
            history_filename=history_filename,
            rstate=rstate)

        sampler.run_nested(dlogz_init=0.1,
                           print_progress=printing,
                           maxiter=500)

        # Check that history file was created and contains expected data
        assert os.path.exists(history_filename), "History file was not created"

        # Read the history file and verify completeness
        with h5py.File(history_filename, 'r') as f:
            # Check that evaluation history datasets exist
            assert 'evaluation_u' in f, "sampling_u dataset not found in history file"
            assert 'evaluation_v' in f, "sampling_v dataset not found in history file"
            assert 'evaluation_logl' in f, "sampling_logl dataset not found in history file"

            # Check that sampling_accepted is not present (removed per requirements)
            assert 'sampling_accepted' not in f, "sampling_accepted should not be present in history file"

            # Get the length of evaluation history
            evaluation_history_length = len(f['evaluation_logl'])

            # The evaluation history should contain all likelihood evaluations (including initial live points)
            ncalls = sampler.ncall

            # Verify completeness: evaluation history length should equal total ncalls
            assert evaluation_history_length == ncalls, \
                f"Dynamic sampler evaluation history incomplete: {evaluation_history_length} entries but {ncalls} likelihood calls"

            # Additional checks: all arrays should have same length
            assert len(
                f['evaluation_u']
            ) == evaluation_history_length, "sampling_u length mismatch"
            assert len(
                f['evaluation_v']
            ) == evaluation_history_length, "sampling_v length mismatch"

            # Check data integrity: no NaN values
            assert not np.any(np.isnan(
                f['evaluation_logl'][:])), "sampling_logl contains NaN values"
            assert not np.any(np.isnan(
                f['evaluation_u'][:])), "sampling_u contains NaN values"
            assert not np.any(np.isnan(
                f['evaluation_v'][:])), "sampling_v contains NaN values"

    finally:
        # Clean up temporary file
        try:
            os.unlink(history_filename)
        except FileNotFoundError:
            pass


def test_ncall_consistency():
    # sampler.ncall, sum of per-sample ncall and the final progress ncall
    # must all equal the actual number of likelihood calls
    ncalls = [0]

    def loglike_count(x):
        ncalls[0] += 1
        return loglike(x)

    last = {}

    def print_func(results, niter, ncall, **kwargs):
        last['ncall'] = ncall

    sampler = dynesty.NestedSampler(loglike_count,
                                    prior_transform,
                                    2,
                                    nlive=nlive,
                                    sample='rwalk',
                                    rstate=get_rstate())
    sampler.run_nested(print_func=print_func)
    assert sampler.ncall == ncalls[0]
    assert sampler.results.ncall.sum() == ncalls[0]
    assert last['ncall'] == ncalls[0]


@pytest.mark.parametrize('dynamic', [False, True])
def test_livepoints_not_modified(dynamic):
    # The arrays provided by the user must not change during the run
    rstate = get_rstate()
    live_u = rstate.uniform(size=(nlive, 2))
    live_v = np.array([prior_transform(_) for _ in live_u])
    live_logl = np.array([loglike(_) for _ in live_v])
    live_logl[0] = -np.inf
    live_points = [live_u, live_v, live_logl]
    orig = [_.copy() for _ in live_points]
    if dynamic:
        sampler = dynesty.DynamicNestedSampler(loglike,
                                               prior_transform,
                                               2,
                                               nlive=nlive,
                                               rstate=rstate)
        sampler.run_nested(maxiter=10,
                           live_points=live_points,
                           print_progress=printing)
    else:
        sampler = dynesty.NestedSampler(loglike,
                                        prior_transform,
                                        2,
                                        nlive=nlive,
                                        live_points=live_points,
                                        rstate=rstate)
        sampler.run_nested(maxiter=10, print_progress=printing)
    for new, old in zip(live_points, orig):
        assert np.array_equal(new, old)
