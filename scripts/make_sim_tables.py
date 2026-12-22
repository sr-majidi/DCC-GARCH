"""
LaTeX tables of the Monte Carlo study. Run simulate_DCC.py first, then just run this file.

Reads  results/monte_carlo/results.csv   (one row per replication x estimator)
Writes OUT/tables_sec6.tex  three tables, with the labels of the thesis (they need the booktabs package):
    tab:sec5_params     mean, bias and SD of the estimates of alpha and beta
    tab:sec5_loss       mean and SD of the out-of-sample loss; the smallest mean for each N is in bold
    tab:sec5_converged  number of fits that did not converge (Failed), and how many of them stopped at the iteration limit MAXITER (Limit)
                        (the second column needs the `status` column of results.csv; older files do not have it)
All fits enter the first two tables, converged or not. If the number of replications of some N is smaller than
TOTAL_REPS / N, the captions say "Preliminary results".
"""
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------ settings (keep TOTAL_REPS and TRUE in line with simulate_DCC.py)
ROOT = Path(__file__).resolve().parents[1]     # scripts/ -> repository root
RESULTS = ROOT / 'results' / 'monte_carlo' / 'results.csv'
OUT = ROOT / 'results' / 'tables'
TOTAL_REPS = 100_000
TRUE = {'alpha': 0.05, 'beta': 0.93}
ITERATION_LIMIT = 9                            # SciPy's SLSQP exit status for "iteration limit reached"
NAMES = {('mle', 'sample'): 'Full-DCC-S', ('mle', 'linear'): 'Full-DCC-LS', ('mle', 'nls'): 'Full-DCC-NLS',
         ('mscle', 'sample'): 'MSCLE-DCC-S', ('mscle', 'linear'): 'MSCLE-DCC-LS', ('mscle', 'nls'): 'MSCLE-DCC-NLS'}


def num(x, digits=4):
    """$-0.0115$; a negative value that rounds to zero is printed without the sign."""
    t = f'{abs(x):.{digits}f}'
    return f'${"-" if x < 0 and float(t) != 0 else ""}{t}$'


def summarize(res):
    g = res.groupby(['size', 'likelihood', 'target'])
    out = pd.DataFrame({'reps': g.size(), 'loss_mean': g.loss.mean(), 'loss_sd': g.loss.std(),
                        'loss_missing': g.loss.apply(lambda x: x.isna().sum()),
                        'not_converged': g.converged.apply(lambda c: int((~c.astype(bool)).sum()))})
    for p, true in TRUE.items():
        out[f'{p}_mean'] = g[p].mean()
        out[f'{p}_bias'] = out[f'{p}_mean'] - true
        out[f'{p}_sd'] = g[p].std()
    if 'status' in res:
        out['at_limit'] = g.status.apply(lambda s: int((s == ITERATION_LIMIT).sum()))
    return out


def params_table(s, sizes, note):
    L = [r'\begin{table}[htbp]', r'\centering', r'\small',
         r'\caption{Monte Carlo estimates of the DCC parameters $(\alpha,\beta)$ for each candidate estimator. '
         rf'The true values are $(\alpha,\beta)=({TRUE["alpha"]},{TRUE["beta"]})$. Bias is the average estimate minus the true '
         r'value and SD is the standard deviation of the estimates across replications. The number of replications is '
         r'$M=10^5/N$.' + note + '}',
         r'\label{tab:sec5_params}',
         r'\begin{tabular}{l rrr rrr}', r'\toprule',
         r' & \multicolumn{3}{c}{$\alpha$} & \multicolumn{3}{c}{$\beta$} \\',
         r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
         r'Estimator & Mean & Bias & SD & Mean & Bias & SD \\']
    for size in sizes:
        reps = int(s.loc[size].reps.iloc[0])
        L += [r'\midrule', rf'\multicolumn{{7}}{{l}}{{\textit{{$N={size}$ ($M={reps}$)}}}} \\']
        for key, name in NAMES.items():
            r = s.loc[(size, *key)]
            L.append(' & '.join([name] + [num(r[f'{p}_{k}']) for p in TRUE for k in ('mean', 'bias', 'sd')]) + r' \\')
    return L + [r'\bottomrule', r'\end{tabular}', r'\end{table}']


def loss_table(s, sizes, note):
    best = {size: s.loc[size].loss_mean.min() for size in sizes}
    missing = int(s.loss_missing.sum())
    extra = (f' {missing} forecast{"s were" if missing > 1 else " was"} not positive definite and left out.'
             if missing else '')
    L = [r'\begin{table}[htbp]', r'\centering', r'\small',
         r'\caption{Average out-of-sample loss $\widehat{\mathcal{L}}$ of each candidate estimator, computed for the '
         r'one-step-ahead forecast of the conditional covariance matrix. Mean and SD are taken across replications; the '
         r'smallest mean for each $N$ is in bold.' + extra + note + '}',
         r'\label{tab:sec5_loss}',
         r'\begin{tabular}{l' + ' rr' * len(sizes) + '}', r'\toprule',
         ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{$N={size}$}}' for size in sizes) + r' \\',
         ' '.join(rf'\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(sizes))),
         'Estimator & ' + ' & '.join('Mean & SD' for _ in sizes) + r' \\', r'\midrule']
    for key, name in NAMES.items():
        cells = [name]
        for size in sizes:
            r = s.loc[(size, *key)]
            mean = num(r.loss_mean)
            cells += [rf'$\mathbf{{{mean.strip("$")}}}$' if r.loss_mean == best[size] else mean, num(r.loss_sd)]
        L.append(' & '.join(cells) + r' \\')
    return L + [r'\bottomrule', r'\end{tabular}', r'\end{table}']


def converged_table(s, sizes, note):
    limit = 'at_limit' in s
    per = 2 if limit else 1
    head = r'Failed' + (r' & Limit' if limit else '')
    L = [r'\begin{table}[htbp]', r'\centering', r'\small',
         r'\caption{Number of fits of the DCC parameters that did not converge (Failed), out of $M=10^5/N$ replications'
         + (r', and number of those that stopped because the iteration limit of the optimizer was reached (Limit)' if limit else '')
         + '. Their estimates are those of the last iteration, and they are included in the other tables.' + note + '}',
         r'\label{tab:sec5_converged}',
         r'\begin{tabular}{l' + ' ' + ' '.join('r' * per for _ in sizes) + '}', r'\toprule',
         ' & ' + ' & '.join(rf'\multicolumn{{{per}}}{{c}}{{$N={size}$}}' for size in sizes) + r' \\',
         ' '.join(rf'\cmidrule(lr){{{2 + per * i}-{1 + per * (i + 1)}}}' for i in range(len(sizes))),
         'Estimator & ' + ' & '.join(head for _ in sizes) + r' \\', r'\midrule']
    for key, name in NAMES.items():
        cells = [name]
        for size in sizes:
            r = s.loc[(size, *key)]
            cells += [f'${int(r.not_converged)}$'] + ([f'${int(r.at_limit)}$'] if limit else [])
        L.append(' & '.join(cells) + r' \\')
    return L + [r'\bottomrule', r'\end{tabular}', r'\end{table}']


def main():
    res = pd.read_csv(RESULTS)
    s = summarize(res)
    sizes = sorted(s.index.get_level_values('size').unique())
    complete = all(int(s.loc[size].reps.min()) == TOTAL_REPS // size for size in sizes)
    note = '' if complete else r' \textbf{Preliminary results.}'
    text = ('% Generated by scripts/make_sim_tables.py from results/monte_carlo/results.csv; do not edit by hand.\n'
            + '\n'.join(params_table(s, sizes, note)) + '\n\n' + '\n'.join(loss_table(s, sizes, note)) + '\n\n'
            + '\n'.join(converged_table(s, sizes, note)) + '\n')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'tables_sec6.tex').write_text(text)
    print('written', OUT / 'tables_sec6.tex', '' if complete else '(preliminary: some sizes have fewer replications than planned)')
    print(s[['reps', 'not_converged'] + (['at_limit'] if 'at_limit' in s else [])].to_string())


if __name__ == '__main__':
    main()
