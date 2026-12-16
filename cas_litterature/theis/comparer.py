"""Exact posterior (Bayes rule on a grid of the support) against esmda.

The prior is uniform: the grid covers its support.

    python comparer.py        # after `esmda run config.yaml`
"""

from pathlib import Path

import numpy as np
from theis import TRUTH, drawdown

HERE = Path(__file__).resolve().parent
BOUNDS = {"T": (1e-5, 1e-3), "S": (1e-6, 1e-5)}
BATCH = 200000


def exact(n=1201, window=None):
    """Return {name: (mean, std)} of the exact posterior.

    Grid n × n on the support of the prior, then (window) on mean ± 10
    standard deviations: the prior is uniform, the posterior is negligible
    outside this window.
    """
    d = np.loadtxt(HERE / "mesures" / "rabattement.txt")[:, 1]
    bounds = window or BOUNDS
    T, S = np.meshgrid(
        np.linspace(*bounds["T"], n),
        np.linspace(*bounds["S"], n),
        indexing="ij",
    )
    T, S = T.ravel(), S.ravel()
    logl = np.concatenate(
        [
            -0.5 * (((drawdown(T[s], S[s]) - d) / 1e-3) ** 2).sum(1)
            for s in (slice(i, i + BATCH) for i in range(0, T.size, BATCH))
        ]
    )
    w = np.exp(logl - logl.max())
    w /= w.sum()
    out = {}
    for k, v in (("T", T), ("S", S)):
        mean = np.sum(w * v)
        out[k] = (mean, np.sqrt(np.sum(w * (v - np.sum(w * v)) ** 2)))
    return out


if __name__ == "__main__":
    ref = exact()
    ref = exact(
        window={
            k: (max(m - 10 * sd, lo), min(m + 10 * sd, hi))
            for (k, (m, sd)), (lo, hi) in zip(ref.items(), BOUNDS.values())
        }
    )
    with np.load(HERE / "resultats" / "iteration_4" / "parametres.npz") as f:
        e = {k: f[k] for k in ("T", "S")}
    for k in ("T", "S"):
        print(
            f"{k}  vérité {TRUTH[k]:.4e}   exact {ref[k][0]:.4e} ± "
            f"{ref[k][1]:.2e}   esmda {e[k].mean():.4e} ± "
            f"{e[k].std(ddof=1):.2e}"
        )
