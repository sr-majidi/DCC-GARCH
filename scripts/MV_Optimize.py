"""
Portfolio construction and out-of-sample performance evaluation of MV Portfolios.

For every estimation date, size and estimator, the one-step-ahead forecast H of estimate_DCC.py gives four portfolios:
    gmv      minimum variance                                w'1 = 1
    gmv_lo   minimum variance, long only                     w'1 = 1, w >= 0
    mom      minimum variance with a momentum target         w'1 = 1, w'm = mean(m)
    mom_lo   the same, long only                             w'1 = 1, w'm = mean(m), w >= 0
where m is the geometric mean return of each stock over days -252, ..., -22 of the estimation window. The benchmark `ew`
is the equally weighted portfolio of the same stocks. The weights are set at the estimation date and the number of
shares is held fixed over the holding period; a stock whose return goes missing stays in cash until the next date.

Output: OUT/weights/w_<date>_N<size>_<likelihood>_<target>.csv   weights (existing files are not recomputed:
                                                                 delete this folder after re-running the estimation)
        OUT/daily_N<size>.csv                                    daily out-of-sample returns of all portfolios
        OUT/performance.csv                                      AV, SD, SR (annualized) of all portfolios
All estimators of a size are compared on the same dates: those for which every forecast is available.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import osqp
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]     # scripts/ -> repository root
sys.path.insert(0, str(ROOT))
from src.utils.pl_proc import init_worker  # noqa: E402

# ------------------------------------------------ settings
UNIVERSE = ROOT / 'data' / 'universe'
FORECASTS = ROOT / 'results' / 'estimates' / 'forecasts'
OUT = ROOT / 'results' / 'portfolios'
SIZES = (100, 500, 1000)
LIKELIHOODS = ('mle', 'mscle')
TARGETS = ('sample', 'linear', 'nls')
PORTFOLIOS = ('gmv', 'gmv_lo', 'mom', 'mom_lo')
MOM_LONG, MOM_SKIP = 252, 21
WORKERS = min(72, os.cpu_count())


# ------------------------------------------------ weights
def long_only(H, A, b):
    """argmin w'Hw  subject to  A w = b, w >= 0  (quadratic programme solved with OSQP)."""
    N = H.shape[0]
    polish = 'polishing' if int(osqp.__version__.split('.')[0]) >= 1 else 'polish'
    solver = osqp.OSQP()
    solver.setup(sparse.triu(sparse.csc_matrix(H * 1e4), format='csc'), np.zeros(N),     # H rescaled for the solver
                 sparse.vstack([sparse.csc_matrix(A), sparse.identity(N)], format='csc'),
                 np.r_[b, np.zeros(N)], np.r_[b, np.full(N, np.inf)],
                 eps_abs=1e-10, eps_rel=1e-10, max_iter=100_000, verbose=False, **{polish: True})
    res = solver.solve()
    if not res.info.status.startswith('solved'):
        raise RuntimeError(f'OSQP: {res.info.status}')
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def portfolio_weights(H, m):
    """The four weight vectors, in the order of PORTFOLIOS."""
    one = np.ones(len(m))
    chol = cho_factor(H)
    Hi1, Him = cho_solve(chol, one), cho_solve(chol, m)
    A, B, C, R = one @ Hi1, one @ Him, m @ Him, m.mean()
    D = A * C - B ** 2
    #### Compute the portfolio weights and return them as a numpy array
    return np.column_stack([Hi1 / A,
                            long_only(H, one[None, :], [1.0]),
                            ((C - R * B) * Hi1 + (R * A - B) * Him) / D,
                            long_only(H, np.vstack([one, m]), [1.0, R])])


def weight_file(date, size, likelihood, target):
    return OUT / 'weights' / f'w_{date}_N{size}_{likelihood}_{target}.csv'


def weight_task(date, size, likelihood, target):
    """Read one forecast, compute and save the weights."""
    H = pd.read_csv(FORECASTS / f'H_{date}_N{size}_{likelihood}_{target}.csv', index_col=0)
    est = pd.read_csv(UNIVERSE / f'est_{date}.csv', index_col=0, usecols=range(size + 1))
    assert list(H.columns) == list(est.columns), 'forecast and universe have different stocks'
    m = np.prod(1 + est.to_numpy()[-MOM_LONG:-MOM_SKIP], axis=0) ** (1 / (MOM_LONG - MOM_SKIP)) - 1
    W = pd.DataFrame(portfolio_weights(H.to_numpy(), m), index=pd.Index(est.columns, name='PERMNO'), columns=PORTFOLIOS)
    file = weight_file(date, size, likelihood, target)
    W.to_csv(file.with_suffix('.tmp'))
    file.with_suffix('.tmp').replace(file)                  # an interrupted run never leaves a half-written file


# ------------------------------------------------ out-of-sample returns
def hold(R, W):
    """Daily returns of buying the weights W (N x K) and holding the shares over the returns R (days x N)."""
    growth = np.vstack([np.ones(R.shape[1]), np.cumprod(1 + np.nan_to_num(R), axis=0)])   # missing return = cash
    value = growth @ W
    return value[1:] / value[:-1] - 1


def evaluate(size, dates):
    """Daily returns and performance measures of every portfolio of one size over the given estimation dates."""
    estimators = [(l, t) for l in LIKELIHOODS for t in TARGETS]
    names = [f'{l}_{t}_{p}' for l, t in estimators for p in PORTFOLIOS] + ['ew']
    blocks = []
    for date in dates:
        R = pd.read_csv(UNIVERSE / f'hold_{date}.csv', index_col=0, usecols=range(size + 1))
        W = [pd.read_csv(weight_file(date, size, l, t), index_col=0) for l, t in estimators]
        assert all(list(w.index.astype(str)) == list(R.columns) for w in W)
        W = np.column_stack([w[list(PORTFOLIOS)].to_numpy() for w in W] + [np.full(size, 1 / size)])
        blocks.append(pd.DataFrame(hold(R.to_numpy(), W), index=R.index, columns=names))
    daily = pd.concat(blocks).rename_axis('date')
    assert daily.index.is_unique, 'holding periods overlap: STEP and HOLD of build_universe.py must be equal'
    daily.to_csv(OUT / f'daily_N{size}.csv')

    av, sd = 252 * daily.mean(), np.sqrt(252) * daily.std()
    perf = pd.DataFrame({'AV': av, 'SD': sd, 'SR': av / sd, 'n_days': len(daily)})
    perf.loc[(daily <= -1).any(), ['AV', 'SD', 'SR']] = np.nan          # the portfolio lost all of its value
    parts = [n.split('_', 2) if n != 'ew' else ['-', '-', 'ew'] for n in names]
    keys = pd.DataFrame(parts, columns=['likelihood', 'target', 'portfolio'], index=names)
    keys.insert(0, 'size', size)
    return keys.join(perf)


def main():
    (OUT / 'weights').mkdir(parents=True, exist_ok=True)
    all_dates = sorted(f.stem[len('est_'):] for f in UNIVERSE.glob('est_*.csv'))
    keys = [(d, s, l, t) for s in sorted(SIZES, reverse=True) for d in all_dates for l in LIKELIHOODS for t in TARGETS]
    tasks = [k for k in keys if (FORECASTS / 'H_{}_N{}_{}_{}.csv'.format(*k)).exists() and not weight_file(*k).exists()]
    print(f'{len(tasks)} weight tasks, {WORKERS} workers', flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=(1,)) as pool:
        futures = {pool.submit(weight_task, *k): k for k in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            if future.exception():
                print('FAILED {} N={} {}-{}: '.format(*futures[future]) + str(future.exception()), flush=True)
            if i % 100 == 0 or i == len(tasks):
                print(f'  {i}/{len(tasks)}', flush=True)

    performance = []
    for size in SIZES:
        dates = [d for d in all_dates
                 if all(weight_file(d, size, l, t).exists() for l in LIKELIHOODS for t in TARGETS)]
        print(f'N={size}: evaluating {len(dates)} of {len(all_dates)} dates'
              + ('' if len(dates) == len(all_dates) else '  <-- INCOMPLETE, not a final result'), flush=True)
        if dates:
            performance.append(evaluate(size, dates))
    if performance:
        perf = pd.concat(performance)
        perf.to_csv(OUT / 'performance.csv', index=False)
        print(perf.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
