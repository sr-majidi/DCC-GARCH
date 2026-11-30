"""Throughput of the full-likelihood evaluation for several (workers, BLAS threads) layouts. Run from the repository root."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '.')
import numpy as np
from src.models.DCC import DCC
from src.utils.pl_proc import init_worker

N, T = 1000, 100                 # T is cut from 1250 to keep the test short
LAYOUTS = [(4, 9), (9, 4), (18, 2), (36, 1), (72, 1)]    # (workers, threads per worker)

def one_eval(seed):
    eps = np.random.default_rng(seed).standard_normal((T, N))
    S = 0.7 * np.eye(N) + 0.3
    t = time.perf_counter()
    DCC._nllf_full(np.array([0.05, 0.93]), eps, S)
    return time.perf_counter() - t

if __name__ == '__main__':
    for w, k in LAYOUTS:
        with ProcessPoolExecutor(w, initializer=init_worker, initargs=(k,)) as pool:
            sec = np.mean(list(pool.map(one_eval, range(w))))
        full = sec * 1250 / T
        print(f'{w:3d} workers x {k} threads: {full:7.1f} s per evaluation (T=1250), '
              f'{w / full * 3600:7.0f} evaluations per hour', flush=True)
