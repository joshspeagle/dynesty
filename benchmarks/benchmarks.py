"""
Benchmarks of dynesty, run by asv (see TESTING.md).

Only the public interface is used, so the same file can be run on
old and new versions of the code.
"""
import numpy as np
import dynesty

SEEDS = range(8)


def gaussian(ndim):
    """ Correlated Gaussian in the middle of the unit cube """
    icov = np.linalg.inv(0.05**2 * (0.5 * np.eye(ndim) + 0.5))

    def loglike(x):
        return -0.5 * (x - 0.5) @ icov @ (x - 0.5)

    return loglike


def four_modes(ndim):
    """ Four well separated round Gaussians """
    centers = np.full((4, ndim), 0.25)
    centers[1] = 0.75
    centers[2, 0] = 0.75
    centers[3, 1:] = 0.75

    def loglike(x):
        return np.logaddexp.reduce(-0.5 * np.sum(
            (x - centers)**2, axis=1) / 0.02**2)

    return loglike


# likelihood, ndim, nlive, sample, number of dynamic batches
# asv does not notice changes here, so remove .asv/results after making them
PROBLEMS = {
    'static-unif-4modes': (four_modes, 3, 200, 'unif', 0),
    'static-rwalk-gauss': (gaussian, 8, 100, 'rwalk', 0),
    'static-rslice-gauss': (gaussian, 8, 60, 'rslice', 0),
    'dynamic-unif-gauss': (gaussian, 4, 100, 'unif', 3),
}


def run(problem, seed):
    """ Do one run and return the number of likelihood calls """
    make_loglike, ndim, nlive, sample, nbatch = PROBLEMS[problem]
    true_loglike = make_loglike(ndim)
    ncall = 0

    # The calls are counted here rather than taken from the results
    # to not depend on dynesty's own accounting
    def loglike(x):
        nonlocal ncall
        ncall += 1
        return true_loglike(x)

    kwargs = dict(nlive=nlive,
                  sample=sample,
                  rstate=np.random.default_rng(seed))
    if nbatch == 0:
        sampler = dynesty.NestedSampler(loglike, lambda u: u, ndim, **kwargs)
        sampler.run_nested(dlogz=0.1, print_progress=False)
    else:
        sampler = dynesty.DynamicNestedSampler(loglike, lambda u: u, ndim,
                                               **kwargs)
        sampler.run_nested(dlogz_init=0.1, maxbatch=0, print_progress=False)
        # full batches, as their number of calls varies little between seeds
        for _ in range(nbatch):
            sampler.add_batch(nlive=nlive, mode='full', print_progress=False)
    return ncall


class Sampling:
    params = list(PROBLEMS)
    param_names = ['problem']
    timeout = 600
    # asv needs enough samples to tell a slowdown from noise
    repeat = 5

    def track_ncall(self, problem):
        """ Likelihood calls per run, averaged over the seeds """
        return np.mean([run(problem, seed) for seed in SEEDS])

    track_ncall.unit = 'calls'

    def time_run(self, problem):
        """ Time of one run, with a likelihood that costs almost nothing """
        run(problem, 0)
