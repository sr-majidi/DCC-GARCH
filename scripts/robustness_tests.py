"""
Tests of the out-of-sample standard deviations (Ledoit and Wolf, 2011, "Robust performance hypothesis testing with the
variance"). Run portfolios.py first, then just run this file.

For two daily return series a and b the statistic is log(SD_a / SD_b); negative means that a has the lower SD.
  * standard error: delta method with a prewhitened quadratic-spectral HAC estimate of the long-run covariance of
    (r_a, r_b, r_a^2, r_b^2);
  * two-sided p-value: studentized circular block bootstrap (the series are resampled jointly), with the block length of
    Politis and White (2004) / Patton, Politis and White (2009).
Comparisons, for every size and portfolio:
    target       linear and nls against sample, for both likelihoods
    likelihood   mle against mscle, for the three targets
    benchmark    each of the six estimators against the equally weighted portfolio
The p-values are not adjusted for multiple testing.

Output: OUT/sd_tests.csv      one row per comparison; `block` is the block length used for its family (the largest
                              estimate over the series of the family), `block_pair` the estimate from the comparison's
                              own two series and their squares
        OUT/block_sizes.csv   the estimated block length of every series (returns and squared returns) of every family
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]     # scripts/ -> repository root
sys.path.insert(0, str(ROOT))
from src.modules.bootstrap_params import bootstrap_block_size   # noqa: E402
from src.utils.pl_proc import init_worker                       # noqa: E402

# ------------------------------------------------ settings
OUT = ROOT / 'results' / 'portfolios'
SIZES = (100, 500, 1000)
PORTFOLIOS = ('gmv', 'gmv_lo', 'mom', 'mom_lo')
LIKELIHOODS = ('mle', 'mscle')
TARGETS = ('sample', 'linear', 'nls')
REPS, SEED = 2000, 1776
WORKERS = min(36, os.cpu_count())


def families(portfolio):
    """The pairs (a, b) of return series to compare, by family."""
    c = lambda likelihood, target: f'{likelihood}_{target}_{portfolio}'
    return {'target': [(c(l, t), c(l, 'sample')) for l in LIKELIHOODS for t in TARGETS if t != 'sample'],
            'likelihood': [(c('mle', t), c('mscle', t)) for t in TARGETS],
            'benchmark': [(c(l, t), 'ew') for l in LIKELIHOODS for t in TARGETS]}


def log_sd_ratio(m1a, m2a, m1b, m2b):
    """log(SD_a / SD_b) from the first two raw moments, and its gradient with respect to (m1a, m1b, m2a, m2b)."""
    va, vb = m2a - m1a ** 2, m2b - m1b ** 2
    gradient = np.stack([-m1a / va, m1b / vb, 1 / (2 * va), -1 / (2 * vb)], -1)
    return 0.5 * (np.log(va) - np.log(vb)), gradient


def hac(y):
    """Long-run covariance of the rows of y: VAR(1) prewhitening, quadratic-spectral kernel, Andrews (1991) bandwidth."""
    k = y.shape[1]
    v = y - y.mean(0)
    A = np.linalg.lstsq(v[:-1], v[1:], rcond=None)[0].T                      # v_t = A v_{t-1} + e_t
    U, s, Vt = np.linalg.svd(A)
    A = U @ np.diag(np.minimum(s, 0.97)) @ Vt                                # Andrews-Monahan truncation
    e = v[1:] - v[:-1] @ A.T
    n = len(e)
    num = den = 0.0
    for x in e.T:                                                            # AR(1) fits for the bandwidth
        rho = np.clip((x[1:] @ x[:-1]) / (x[:-1] @ x[:-1]), -0.97, 0.97)
        s2 = np.mean((x[1:] - rho * x[:-1]) ** 2)
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    bandwidth = 1.3221 * (num / den * n) ** 0.2
    psi = e.T @ e / n
    for j in range(1, min(n - 1, int(np.ceil(40 * bandwidth))) + 1):
        x = 6 * np.pi * j / bandwidth / 5
        weight = 25 / (12 * np.pi ** 2 * (j / bandwidth) ** 2) * (np.sin(x) / x - np.cos(x))
        gamma = e[j:].T @ e[:-j] / n
        psi = psi + weight * (gamma + gamma.T)
    B = np.linalg.inv(np.eye(k) - A)
    return B @ psi @ B.T


def test_family(task):
    """All comparisons of one size x portfolio x family; they share the block length and the bootstrap samples."""
    size, portfolio, family = task
    pairs = families(portfolio)[family]
    names = sorted({name for pair in pairs for name in pair})
    daily = pd.read_csv(OUT / f'daily_N{size}.csv', usecols=names)[names]
    R = daily.to_numpy(float)
    if not np.isfinite(R).all():
        print(f'N={size} {portfolio} {family}: SKIPPED (missing returns)', flush=True)
        return [], pd.DataFrame()
    T = len(R)
    labels = [(name, kind) for kind in ('return', 'squared return') for name in names]
    block_sizes = bootstrap_block_size(pd.DataFrame(np.column_stack([R, R ** 2]), columns=range(2 * len(names))))
    block_sizes.index = pd.MultiIndex.from_tuples(labels, names=['series', 'kind'])
    circular = block_sizes['Circular Bootstrap']
    block = max(int(np.ceil(circular.max())), 1)
    block_table = block_sizes.reset_index().rename(columns={'Stationary Bootstrap': 'stationary', 'Circular Bootstrap': 'circular',
                                                            'Moving-Blocks Bootstrap': 'moving_blocks'})
    block_table.insert(0, 'family', family)
    block_table.insert(0, 'portfolio', portfolio)
    block_table.insert(0, 'size', size)
    block_table['used'] = block
    blocks = int(round(T / block))
    n = blocks * block

    # ---- original sample
    columns = [(names.index(a), names.index(b)) for a, b in pairs]
    delta, se, mean = np.empty(len(pairs)), np.empty(len(pairs)), []
    for h, (i, j) in enumerate(columns):
        y = np.column_stack([R[:, i], R[:, j], R[:, i] ** 2, R[:, j] ** 2])
        delta[h], gradient = log_sd_ratio(*y.mean(0)[[0, 2, 1, 3]])
        se[h] = np.sqrt(gradient @ hac(y) @ gradient / T)
        mean.append(y.mean(0))
    t = delta / se

    # ---- studentized circular block bootstrap
    rng = np.random.default_rng(SEED)
    t_star = np.empty((REPS, len(pairs)))
    for first in range(0, REPS, 100):                                        # in chunks, to limit memory
        r = min(100, REPS - first)
        index = ((rng.integers(0, T, (r, blocks))[:, :, None] + np.arange(block)) % T).reshape(r, n)
        Rb = R[index]
        for h, (i, j) in enumerate(columns):
            a, b = Rb[..., i], Rb[..., j]
            d, gradient = log_sd_ratio(a.mean(1), (a ** 2).mean(1), b.mean(1), (b ** 2).mean(1))
            y = np.stack([a, b, a ** 2, b ** 2], -1) - mean[h]
            zeta = y.reshape(r, blocks, block, 4).sum(2) / np.sqrt(block)
            psi = np.einsum('rji,rjk->rik', zeta, zeta) / blocks
            s = np.sqrt(np.einsum('ri,rik,rk->r', gradient, psi, gradient) / n)
            t_star[first:first + r, h] = (d - delta[h]) / s
    p_values = np.mean(np.abs(t_star) >= np.abs(t), axis=0)

    sd = daily.std() * np.sqrt(252)
    rows = []
    for h, (a, b) in enumerate(pairs):
        own = circular[[a, b]].max()                                           # the pair's own estimate
        rows.append(dict(size=size, portfolio=portfolio, family=family, a=a, b=b, sd_a=sd[a], sd_b=sd[b],
                         log_sd_ratio=delta[h], se=se[h], t_stat=t[h], p_boot=p_values[h], block=block,
                         block_pair=own, reps=REPS, n_days=T))
    print(f'N={size} {portfolio:7s} {family:10s} block {block:3d} (own: ' + ' '.join(f'{r["block_pair"]:.1f}' for r in rows)
          + ')  p: ' + ' '.join(f'{p:.3f}' for p in p_values), flush=True)
    return rows, block_table


def main():
    sizes = [s for s in SIZES if (OUT / f'daily_N{s}.csv').exists()]
    tasks = [(s, p, f) for s in sizes for p in PORTFOLIOS for f in families(p)]
    print(f'sizes {sizes}: {len(tasks)} families, {REPS} bootstrap replications each', flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=(1,)) as pool:
        results = list(pool.map(test_family, tasks))
    pd.DataFrame([row for rows, _ in results for row in rows]).to_csv(OUT / 'sd_tests.csv', index=False)
    blocks = pd.concat([table for _, table in results if len(table)], ignore_index=True)
    blocks.to_csv(OUT / 'block_sizes.csv', index=False)
    print('written', OUT / 'sd_tests.csv', 'and', OUT / 'block_sizes.csv')

    summary = blocks.groupby(['size', 'portfolio', 'family']).agg(min=('circular', 'min'), max=('circular', 'max'),
                                                                   used=('used', 'first'))
    print('\nEstimated circular-bootstrap block lengths (days), over the series of each test family:')
    print(summary.round(2).to_string())


if __name__ == '__main__':
    main()
