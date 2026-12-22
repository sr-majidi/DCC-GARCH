"""
Monte Carlo study of the DCC estimators

Data-generating process: univariate GARCH(1,1) with (omega, a, b) = (0.01, 0.05, 0.9) for every asset, scalar DCC with
(alpha, beta) = (0.05, 0.93), Gaussian innovations, single-factor correlation matrix S (drawn once per N and held fixed
across replications). BURNIN + T + 1 observations are simulated and the first BURNIN are discarded; the models are
estimated on the next T, and the last one is held out.
Estimators: {full, composite} likelihood x {sample, linear shrinkage, non-linear shrinkage} correlation target.
Loss: out of sample, one value per replication: L(H_hat_{T+1}, H_{T+1}), with H_hat_{T+1} the one-step-ahead forecast of the
fitted model and H_{T+1} the true conditional covariance. It is averaged across replications in summary.csv.

Output: OUT/results.csv  one row per replication x estimator (alpha, beta, loss, converged, nit, nfev, status, fit_sec),
                         appended after every replication, so an interrupted run resumes where it stopped.
                         nit and nfev are the iterations and function evaluations of the DCC step; status 9 means that
                         MAXITER was reached
        OUT/summary.csv  mean, bias and standard deviation of alpha and beta and the mean and sd of the loss, by N and estimator
"""
import sys
import time
import warnings
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import os

import numpy as np
import pandas as pd
import hashlib

ROOT = Path(__file__).resolve().parents[1]     # scripts/ -> repository root
sys.path.insert(0, str(ROOT))
from src.models.DCC import DCC                                                 # noqa: E402
from src.modules.EC_loss import EC_loss, true_cov_factors
from src.modules.corr_simulator import sim_single_corr
from src.modules.corr_target import make_target
from src.utils.pl_proc import init_worker

# ------------------------------------------------ settings
OUT = ROOT / 'results' / 'monte_carlo'
SIZES = (100, 500, 1000)
TOTAL_REPS = 100_000                    # number of replications for each N is TOTAL_REPS / N
T, BURNIN = 1250, 500
DCC_PARAMS = np.array([0.05, 0.93])
GARCH_PARAMS = np.array([0.01, 0.05, 0.9])
LIKELIHOODS = ('mle', 'mscle')
TARGETS = ('sample', 'linear', 'nls')   # 'nls' needs MATLAB (QuEST)
SEED = 1776   #
TOL = None                              # SLSQP tolerance of the DCC step, all N; None = SciPy's default (ftol = 1e-6)
MAXITER = 50                            # cap on the SLSQP iterations of the DCC step; a fit that hits it keeps its last iterate and has converged = False
WORKERS = 72                            # parallel worker processes, one replication each: one per hardware thread (best server benchmark)
THREADS_PER_WORKER = 1                  # BLAS threads inside each worker

@lru_cache(maxsize=None)
def correlation_matrix(size):
    """The single-factor S of this N: one draw per N, fixed across replications (and identical in every worker)."""
    return sim_single_corr(size, np.random.default_rng([SEED, size]))

def replication(size, rep):
    """Simulate one data set, fit the six estimators and score them. Returns one dict per estimator."""
    sim = DCC()
    X = sim.simulate(T + 1, size, BURNIN, correlation_matrix(size), DCC_PARAMS, GARCH_PARAMS, rng=np.random.default_rng([SEED, size, rep]))
    X_est = X[:T]                                                            # estimation sample; day T+1 is held out
    cache, fits = {}, {}
    for target in TARGETS:
        for likelihood in LIKELIHOODS:
            t0 = time.perf_counter()
            model = DCC(likelihood=likelihood, target=make_target(target, cache))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                model.fit(X_est, tol=TOL, maxiter=MAXITER)
            fits[(likelihood, target)] = (model, time.perf_counter() - t0)

    _, H = next(sim.iter_true_cov(T))                                        # true H_{T+1}
    factors = true_cov_factors(H)                                            # shared by all estimators
    X_next = np.vstack([X_est, np.zeros(size)])                              # dummy row: H_{T+1} only uses data up to T
    rows = []
    for (likelihood, target), (model, sec) in fits.items():
        _, H_hat = next(model._iter_cov(X_next, start=T))                    # one-step-ahead forecast
        try:
            loss = EC_loss(H_hat, H, factors)
        except np.linalg.LinAlgError:                                        # H_hat not positive definite
            loss = np.nan
        rows.append(dict(size=size, rep=rep, likelihood=likelihood, target=target, alpha=model.params_[0],
                         beta=model.params_[1], loss=loss, converged=bool(model.opt_.success), nit=int(model.opt_.nit),
                         nfev=int(model.opt_.nfev), status=int(model.opt_.status), fit_sec=sec))
    return rows


def summarize():
    res = pd.read_csv(OUT / 'results.csv')
    g = res.groupby(['size', 'likelihood', 'target'])
    out = pd.DataFrame({'reps': g.size(),
                        'alpha_mean': g.alpha.mean(), 'alpha_bias': g.alpha.mean() - DCC_PARAMS[0], 'alpha_sd': g.alpha.std(),
                        'beta_mean': g.beta.mean(), 'beta_bias': g.beta.mean() - DCC_PARAMS[1], 'beta_sd': g.beta.std(),
                        'loss_mean': g.loss.mean(), 'loss_sd': g.loss.std()})
    out.to_csv(OUT / 'summary.csv')
    print(out.round(4).to_string())


def monte_carlo():
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / 'results.csv'
    if results.exists() and 'nit' not in pd.read_csv(results, nrows=0).columns:
        raise SystemExit(f'{results} was written by an older version without the nit, nfev and status columns; '
                         'move it away (or add the columns) before running again')
    done = set(map(tuple, pd.read_csv(results)[['size', 'rep']].to_numpy())) if results.exists() else set()
    tasks = [(size, rep) for size in sorted(SIZES, reverse=True) for rep in range(TOTAL_REPS // size)
             if (size, rep) not in done]                                 # slowest (largest N) first
    print(f'{len(tasks)} replications, {WORKERS} workers x {THREADS_PER_WORKER} threads', flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=(THREADS_PER_WORKER,)) as pool:
        futures = {pool.submit(replication, size, rep): (size, rep) for size, rep in tasks}
        for future in as_completed(futures):
            size, rep = futures[future]
            try:
                rows = future.result()
            except Exception as err:                                     # keep going; the replication is retried next run
                print(f'N={size} replication {rep + 1}: FAILED ({err})', flush=True)
                continue
            pd.DataFrame(rows).to_csv(results, mode='a', header=not results.exists(), index=False)   # only the parent writes
            print(f'N={size} replication {rep + 1}/{TOTAL_REPS // size} done', flush=True)
    summarize()


if __name__ == '__main__':
    monte_carlo()
