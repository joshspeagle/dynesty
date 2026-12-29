import pickle

import numpy as np
import pytest
from scipy import stats

import dynesty
from dynesty import diagnostics as dydiag
from dynesty import utils as dyutil
from dynesty.internal_samplers import RWalkSampler, SamplerReturn
from utils import get_rstate
"""
Test the convergence diagnostics
"""

NDIM = 5
NLIVE = 200


def loglike(x):
    return -0.5 * np.sum((x - 0.5)**2) / 0.02**2


def loglike_modes(x):
    return np.logaddexp(loglike(x - 0.25), loglike(x + 0.25))


def ptform(u):
    return u


class SerialPool:
    """Runs a queue of chains one after the other"""

    def map(self, func, args):
        return list(map(func, args))


def get_sampler(rstate, func=loglike, nlive=NLIVE, sample='rwalk', **kwargs):
    return dynesty.NestedSampler(func,
                                 ptform,
                                 NDIM,
                                 nlive=nlive,
                                 sample=sample,
                                 rstate=rstate,
                                 **kwargs)


def run(rstate,
        dynamic=False,
        func=loglike,
        sample='rwalk',
        nlive=NLIVE,
        **kwargs):
    if dynamic:
        sampler = dynesty.DynamicNestedSampler(func,
                                               ptform,
                                               NDIM,
                                               sample=sample,
                                               rstate=rstate,
                                               **kwargs)
        sampler.run_nested(nlive_init=nlive,
                           nlive_batch=nlive // 2,
                           maxbatch=4,
                           use_stop=False,
                           print_progress=False)
    else:
        sampler = get_sampler(rstate,
                              func=func,
                              sample=sample,
                              nlive=nlive,
                              **kwargs)
        sampler.run_nested(print_progress=False)
    return sampler.results


class ExactSampler(RWalkSampler):
    """Independent draws from the prior above the threshold of loglike"""

    @staticmethod
    def sample(args):
        rstate = dyutil.get_random_generator(args.rseed)
        radius = 0.02 * np.sqrt(-2 * args.loglstar)
        while True:
            step = rstate.normal(size=NDIM)
            step *= (radius * rstate.uniform()**(1 / NDIM) /
                     np.sqrt(np.sum(step**2)))
            u = 0.5 + step
            if np.all((u > 0) & (u < 1)):
                break
        v = args.prior_transform(u)
        return SamplerReturn(u=u,
                             v=v,
                             logl=args.loglikelihood(v),
                             ncalls=1,
                             evaluation_history=[],
                             tuning_info=None,
                             proposal_stats=dict(u_start=args.u,
                                                 loglstar=args.loglstar))


# with three steps some chains never move
@pytest.mark.parametrize('sample,walks,queue_size', [('rwalk', 3, 1),
                                                     ('rwalk', 25, 1),
                                                     ('rwalk', 25, 20),
                                                     ('slice', None, 1),
                                                     ('rslice', None, 1)])
@pytest.mark.parametrize('dynamic', [False, True])
def test_genealogies(sample, walks, queue_size, dynamic):
    rstate = get_rstate()
    res = run(rstate,
              dynamic,
              sample=sample,
              nlive=50,
              walks=walks,
              queue_size=queue_size,
              pool=SerialPool())
    birth, parent = dydiag._genealogies(res, 20, rstate)
    # the births and deaths reproduce the volumes and the number of live points
    assert np.allclose(dydiag._log_volumes(birth, res.logl), res.logvol)
    nlive = [np.sum((birth < _) & (res.logl >= _)) for _ in res.logl]
    # points at the same likelihood are not counted one by one there
    unique = ~np.isin(res.logl, res.logl[1:][np.diff(res.logl) == 0])
    samples_n = dyutil._get_nsamps_samples_n(res)[1]
    assert np.all((nlive == samples_n)[unique])
    chains = np.nonzero(parent[:, 0] >= 0)[0]
    assert len(chains) > 0.5 * len(parent)
    assert np.all((parent >= 0) == (parent[:, :1] >= 0))
    # the parents were drawn earlier and lie above the threshold
    parent = parent[chains]
    assert np.all(res.samples_it[parent] < res.samples_it[chains][:, None])
    if queue_size == 1:
        assert np.all(res.logl[parent] > birth[chains][:, None])
        # all of them were live, or in earlier batches
        same = (res.samples_batch[parent] == res.samples_batch[chains][:, None]
                if dynamic else np.ones(parent.shape, dtype=bool))
        assert np.all((birth[parent] <= birth[chains][:, None])[same])
        first = ~np.any(same, axis=1)
        assert np.sum(first) == (4 * 25 if dynamic else 0)
        assert np.all(same[~first])


def test_random_starts():
    # The random starts of the batches must follow the same distribution as
    # the actual ones. Compare the volumes and the number of distinct starts.
    rstate = get_rstate()
    ranks = []
    for i in range(12):
        res = run(rstate, dynamic=True, nlive=40, walks=5)
        birth, parent = dydiag._genealogies(res, 100, rstate)
        for bound in res.batch_logl_bounds[1:, 0]:
            cur = parent[birth == bound]
            cur = cur[np.all(cur >= 0, axis=1)]
            for stat in (res.logvol[cur].mean(axis=0),
                         [len(np.unique(_)) for _ in cur.T]):
                stat = stat + 1e-6 * rstate.uniform(size=101)
                ranks.append(np.mean(stat[1:] < stat[0]))
    ranks = np.reshape(ranks, (-1, 2))
    # the error of the mean rank is 0.04
    assert np.all(np.abs(ranks.mean(axis=0) - 0.5) < 0.16)


def test_ancestors():
    birth = np.array([-np.inf, -np.inf, 1, 2, 3])
    parent = np.array([[-1, -1, 1, 2, 3], [-1, -1, 0, 1, 2]]).T
    assert np.all(
        dydiag._ancestors(np.arange(5), birth, parent).T == [[0, 1, 1, 1, 1],
                                                             [0, 1, 0, 1, 0]])
    members = np.array([0, 3, 4])
    # samples born at or below the threshold were live points there
    ancestor = dydiag._ancestors(members, birth, parent, 1)
    assert np.all(ancestor.T == [[0, 2, 2], [0, 1, 2]])


def test_deep_batch():
    # the prior volumes at the start of a batch must not underflow
    logvol = -1000 - 0.1 * np.arange(100)
    starts = dydiag._random_starts(np.arange(100), logvol, 10, (20, 5),
                                   get_rstate())
    assert starts.shape == (20, 5)
    # larger volumes are more likely
    assert starts.mean() < 30


def test_between():
    # with one sample per family the variance of the mean is the usual one
    dev = get_rstate().normal(size=(100, 2))
    dev -= dev.mean(axis=0)
    wt = np.full(100, 0.01)
    between, var_mean, wsq = dydiag._between(dev, wt, np.arange(100)[:, None])
    assert np.allclose(between, dev.var(axis=0))
    assert np.allclose(var_mean, dev.var(axis=0) / 99)
    assert np.allclose(wsq, 0.01)


@pytest.mark.parametrize('queue_size', [1, 30])
@pytest.mark.parametrize('dynamic', [False, True])
def test_ideal(queue_size, dynamic):
    # for ideal sampling the p-values are uniform and the ratios are 1
    rstate = get_rstate()
    pvalues, factors = [], []
    for i in range(30):
        res = run(rstate,
                  dynamic,
                  sample=ExactSampler(),
                  nlive=100,
                  queue_size=queue_size,
                  pool=SerialPool())
        ret = dydiag.rhat(res, nperm=39, rstate=rstate)
        profile = dydiag.rhat_profile(res, nperm=39, rstate=rstate)
        pvalues.append((ret.pvalue, profile.global_pvalue))
        # for this problem the usual error of the mean is right
        weights = res.importance_weights()
        dev = res.samples - weights @ res.samples
        factors.append(ret.mean_error**2 / (weights**2 @ dev**2))
    for pvalue in np.transpose(pvalues):
        pvalue = pvalue[np.isfinite(pvalue)]
        # The possible values are 1/40, 2/40, ..., 1. Each limit is exceeded
        # by chance with a probability of 1e-4.
        nlow = np.sum(pvalue < 0.11)
        assert stats.binom.sf(nlow - 1, len(pvalue), 0.1) > 1e-4
        zscore = (np.mean(pvalue) - 0.5125) / (0.2886 / len(pvalue)**.5)
        assert 2 * stats.norm.sf(np.abs(zscore)) > 1e-4
    assert np.abs(np.nanmean(factors) - 1) < 0.2


def get_medians(res, rstate):
    """
    Medians over a few runs. A limit that a single run exceeds by chance with
    a small probability p is exceeded by the median of three with 3 p^2.
    """
    ret = [dydiag.rhat(_, rstate=rstate) for _ in res]
    profile = [dydiag.rhat_profile(_, rstate=rstate) for _ in res]
    neff = [dyutil.get_neff_from_logwt(_.logwt) for _ in res]
    return dict(
        rhat=np.median([_.rhat.max() for _ in ret]),
        pvalue=np.median([_.pvalue for _ in ret]),
        nfamilies=np.median([_.nfamilies for _ in ret]),
        ess=np.median([_.ess.min() / n for _, n in zip(ret, neff)]),
        profile=np.median([np.median(_.rhat.max(axis=1)) for _ in profile]),
        profile_pvalue=np.median([np.median(_.pvalue) for _ in profile]),
        global_pvalue=np.median([_.global_pvalue for _ in profile]))


@pytest.mark.parametrize('sample,args', [('rwalk', dict(walks=3)),
                                         ('rslice', dict(slices=1))])
@pytest.mark.parametrize('dynamic', [False, True])
def test_short_chains(sample, args, dynamic):
    rstate = get_rstate()
    res = [run(rstate, dynamic, sample=sample, **args) for i in range(3)]
    ret = get_medians(res, rstate)
    assert ret['rhat'] > 1.02
    assert ret['pvalue'] < 0.02
    assert ret['ess'] < 0.5
    assert ret['profile'] > 1.1
    assert ret['profile_pvalue'] < 0.02
    assert ret['global_pvalue'] < 0.02


def test_long_chains():
    rstate = get_rstate()
    res = [run(rstate, dynamic=True, walks=100) for i in range(3)]
    ret = get_medians(res, rstate)
    assert ret['rhat'] < 1.03
    assert ret['profile'] < 1.1
    # ideal sampling gives the smallest possible value, 1/101, in 1% of runs
    assert ret['pvalue'] > 1e-2
    assert ret['global_pvalue'] > 1e-2
    assert ret['nfamilies'] > 5


@pytest.mark.parametrize('dynamic', [False, True])
def test_modes(dynamic):
    # Chains cannot move between the modes. The batches of a dynamic run
    # inherit the modes from the first batch, so they do not help.
    rstate = get_rstate()
    res = run(rstate, dynamic, func=loglike_modes)
    ret = dydiag.rhat(res, rstate=rstate)
    assert ret.rhat.max() > 1.2
    neff = dyutil.get_neff_from_logwt(res.logwt)
    assert ret.ess.min() < 0.1 * neff
    assert ret.rhat.shape == ret.mean_error.shape == (NDIM, )
    profile = dydiag.rhat_profile(res, rstate=rstate)
    assert profile.rhat.shape == (len(profile.logvol), NDIM)
    assert profile.global_pvalue < 0.02


def test_monitor():
    # the profile of an unfinished run is the start of the final one
    sampler = get_sampler(get_rstate())
    sampler.run_nested(maxiter=1500, print_progress=False)
    ret1 = dydiag.rhat_profile(sampler.results, rstate=get_rstate())
    sampler.run_nested(print_progress=False)
    ret2 = dydiag.rhat_profile(sampler.results, rstate=get_rstate())
    nval = len(ret1.logvol) - 1  # the last threshold is where it stopped
    assert 1 < nval < len(ret2.logvol)
    assert np.allclose(ret1.logvol[:nval], ret2.logvol[:nval])
    assert np.allclose(ret1.rhat[:nval], ret2.rhat[:nval], atol=0.05)


def test_transformation():
    # a monotonic transformation of the parameters must not change rhat
    res = run(get_rstate())
    new = dyutil.results_substitute(res, dict(samples=np.exp(5 * res.samples)))
    ret1 = dydiag.rhat(res, rstate=np.random.default_rng(1))
    ret2 = dydiag.rhat(new, rstate=np.random.default_rng(1))
    assert np.allclose(ret1.rhat, ret2.rhat)


def test_ties():
    # parameters with one or two values must not cause false alarms
    rstate = get_rstate()
    res = []
    for i in range(3):
        cur = run(rstate, nlive=100, walks=100)
        samples = cur.samples.copy()
        samples[:, 0] = 1
        samples[:, 1] = samples[:, 1] > 0.5
        res.append(dyutil.results_substitute(cur, dict(samples=samples)))
    ret = dydiag.rhat(res[0], rstate=rstate)
    assert ret.rhat[0] == 1
    assert ret.mean_error[0] == 0
    assert ret.rhat[1] < 1.05
    rhat = dydiag.rhat_runs(res, rstate=rstate)
    assert rhat[0] == 1
    assert rhat[1] < 1.05


def test_undefined():
    # if nlive is very small everything descends from one point in most runs
    rstate = get_rstate()
    ret = [dydiag.rhat(run(rstate, nlive=12), rstate=rstate) for i in range(5)]
    assert np.any([_.nfamilies < 2 for _ in ret])
    for cur in ret:
        assert np.isnan(cur.pvalue) == (cur.nfamilies < 2)
        assert np.all(np.isnan(cur.rhat) == (cur.nfamilies < 2))
    # uniform sampling has no chains
    res = run(rstate, sample='unif', nlive=50)
    ret = dydiag.rhat(res, rstate=rstate)
    assert np.isnan(ret.pvalue) and np.all(np.isnan(ret.rhat))
    with pytest.raises(ValueError, match='no chains'):
        dydiag.rhat_profile(res)


def test_runs():
    rstate = get_rstate()
    res = [run(rstate, sample='unif', nlive=100) for i in range(2)]
    res += [run(rstate, dynamic=True, nlive=100, walks=100) for i in range(2)]
    assert dydiag.rhat_runs(res, rstate=rstate).max() < 1.03
    # this stands in for a run that missed a mode
    res[0] = run(rstate, func=lambda x: loglike(x - 0.1), nlive=100)
    assert dydiag.rhat_runs(res, rstate=rstate).max() > 1.5
    with pytest.raises(ValueError):
        dydiag.rhat_runs(res[:1])


def test_errors():
    rstate = get_rstate()
    res = [run(rstate, sample='unif', nlive=50) for i in range(2)]
    for bad in [
            dyutil.merge_runs(res, print_progress=False),
            dyutil.resample_run(res[0], rstate)
    ]:
        with pytest.raises(ValueError):
            dydiag.rhat(bad)
    sampler = get_sampler(rstate)
    sampler.run_nested(maxiter=1000, add_live=False, print_progress=False)
    with pytest.raises(ValueError, match='add_live'):
        dydiag.rhat(sampler.results)


def test_older_version():
    # files from versions that did not save where the batches started
    sampler = dynesty.DynamicNestedSampler(loglike,
                                           ptform,
                                           NDIM,
                                           sample='rwalk',
                                           nlive=50,
                                           rstate=get_rstate())
    sampler.run_nested(maxbatch=1, print_progress=False)
    line, = [
        _ for _ in repr(sampler.results).split('\n')
        if _.strip().startswith('batch_proposal_stats')
    ]
    assert len(line) < 80
    del sampler.saved_run.D['batch_proposal_stats']
    sampler = pickle.loads(pickle.dumps(sampler))
    sampler.add_batch(nlive=50, print_progress=False)
    with pytest.raises(ValueError, match='older version'):
        dydiag.rhat(sampler.results)
