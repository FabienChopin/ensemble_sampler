"""Compare the esmda posterior to a reference and to dageo.

  - a reference by importance sampling from the uniform prior (2e6 draws;
    its effective sample size is printed: it tells whether the reference
    is reliable);
  - dageo, with the code of the example (prior drawn after the measurement
    noise, same rng; parameters clipped to the bounds after each update;
    α = 4 four times).
Only a few combinations are identifiable (the subsidence depends on
cm · h · (3 − 4ν)): k = cm · h · (3 − 4ν) is compared as well.

    python comparer.py        # after `esmda run config.yaml`; needs dageo
"""

import contextlib
import io
from pathlib import Path

import numpy as np
from geertsma import BOUNDS, DSTD, TRUTH, measurements, subsidence

HERE = Path(__file__).resolve().parent
NAMES = list(BOUNDS)
NE = 100


def with_k(p):
    """Return p with k = cm · h · (3 − 4ν) added."""
    p = dict(p)
    p["k"] = p["cm"] * p["epaisseur"] * (3 - 4 * p["nu"])
    return p


def importance(n=2_000_000, batch=200_000, seed=7):
    """Return ({name: (mean, std)}, effective sample size)."""
    obs, _ = measurements()
    rng = np.random.default_rng(seed)
    draws, logw = [], []
    for _ in range(n // batch):
        p = {k: rng.uniform(*BOUNDS[k], batch) for k in NAMES}
        logw.append(-0.5 * (((subsidence(**p) - obs) / DSTD) ** 2).sum(1))
        draws.append(p)
    logw = np.concatenate(logw)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    p = with_k({k: np.concatenate([t[k] for t in draws]) for k in NAMES})
    stats = {
        k: (np.sum(w * v), np.sqrt(np.sum(w * (v - np.sum(w * v)) ** 2)))
        for k, v in p.items()
    }
    return stats, 1 / np.sum(w**2)


def dageo_example():
    """Return the dageo posterior, run as in the example."""
    import dageo

    obs, rng = measurements()
    prior = np.column_stack(
        [rng.uniform(*BOUNDS[k], size=NE) for k in NAMES]
    )

    def forward(P):
        return subsidence(*P.T)

    def restrict(P):
        for j, k in enumerate(NAMES):
            P[:, j] = np.clip(P[:, j], *BOUNDS[k])

    with contextlib.redirect_stdout(io.StringIO()):
        post, _ = dageo.esmda(
            prior,
            forward,
            obs,
            DSTD,
            alphas=4,
            data_prior=forward(prior),
            callback_post=restrict,
            random=rng,
        )
    return with_k({k: post[:, j] for j, k in enumerate(NAMES)})


def _fmt(v):
    return f"{v:.4g}"


if __name__ == "__main__":
    with np.load(HERE / "resultats" / "iteration_4" / "parametres.npz") as f:
        e = with_k({k: f[k] for k in NAMES})
    d = dageo_example()
    ref, ess = importance()
    truth = with_k({k: np.array(v) for k, v in TRUTH.items()})
    print(
        f"Référence par importance : taille d'échantillon effective "
        f"{ess:.0f}"
    )
    print(
        f"{'':12s}{'vérité':>12s}{'référence':>26s}{'esmda':>26s}"
        f"{'dageo':>26s}"
    )
    for k in NAMES + ["k"]:
        columns = (
            ref[k],
            (e[k].mean(), e[k].std(ddof=1)),
            (d[k].mean(), d[k].std(ddof=1)),
        )
        print(
            f"{k:12s}{_fmt(float(truth[k])):>12s}"
            + "".join(f"{_fmt(m):>14s} ± {_fmt(s):<9s}" for m, s in columns)
        )
