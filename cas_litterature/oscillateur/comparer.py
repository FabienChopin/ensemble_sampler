"""Compare the esmda posterior to the exact posterior and to ies.

Exact posterior: Bayes rule on an ω × λ grid, uniform prior.
iterative_ensemble_smoother: code of the example (α = [8, 4, 2, 1]; and
α = 4 four times, like esmda).

    python comparer.py   # after `esmda run config.yaml`;
                         # needs iterative_ensemble_smoother
"""

from pathlib import Path

import numpy as np
from oscillateur import K, measurements, simulate
from scipy import stats

HERE = Path(__file__).resolve().parent
PRIORS = [
    stats.uniform(loc=0.025, scale=0.02),
    stats.uniform(loc=0.0002, scale=0.0002),
]
NE = 100


def exact(n=301):
    """Return [(mean, std) of omega, (mean, std) of lambda]."""
    t, v, err = measurements()
    om, la = np.meshgrid(
        np.linspace(0.025, 0.045, n),
        np.linspace(0.0002, 0.0004, n),
        indexing="ij",
    )
    om, la = om.ravel(), la.ravel()
    x_prev, x = np.zeros(om.size), np.ones(om.size)  # x_0, x_1
    pred = np.zeros((om.size, t.size))
    pred[:, t == 1] = 1.0
    for k in range(2, K):
        x_prev, x = x, x * (2 + om**2 - la**2 * x**2) - x_prev
        pred[:, t == k] = x[:, None]
    logl = -0.5 * (((pred - v) / err) ** 2).sum(1)
    w = np.exp(logl - logl.max())
    w /= w.sum()
    return [
        (np.sum(w * q), np.sqrt(np.sum(w * (q - np.sum(w * q)) ** 2)))
        for q in (om, la)
    ]


def to_prior(A):
    """Map standard Gaussian rows to the uniform priors."""
    return np.vstack(
        [p.ppf(stats.norm().cdf(a)) for a, p in zip(A, PRIORS)]
    )


def ies_example(alpha):
    """Run the code of the example.

    rng(12345): measurements, then prior; ESMDA(seed=42).
    """
    import iterative_ensemble_smoother as ies

    rng = np.random.default_rng(12345)
    t, v, err = measurements()
    rng.normal(size=t.size)  # the draw of the measurements
    A = rng.standard_normal(size=(2, NE))
    smoother = ies.ESMDA(
        covariance=err**2, observations=v, alpha=alpha, seed=42
    )
    for _ in range(smoother.num_assimilations()):
        Y = simulate(*to_prior(A))[:, t].T
        smoother.prepare_assimilation(Y=Y, truncation=1.0)
        A = smoother.assimilate_batch(X=A)
    return to_prior(A)


if __name__ == "__main__":
    with np.load(HERE / "resultats" / "iteration_4" / "parametres.npz") as p:
        e = np.vstack([p["omega"], p["lambda"]])
    rows = [("exact (grille 301²)", exact())]
    rows.append(("esmda, α = 4 ×4", [(q.mean(), q.std(ddof=1)) for q in e]))
    for name, a in (
        ("ies, α = [8,4,2,1]", np.array([8, 4, 2, 1])),
        ("ies, α = 4 ×4", 4),
    ):
        rows.append(
            (name, [(q.mean(), q.std(ddof=1)) for q in ies_example(a)])
        )
    print(f"{'':22s}{'omega':>24s}{'lambda':>28s}")
    for name, r in rows:
        print(f"{name:22s}" + "".join(f"   {m:.5e} ± {s:.2e}" for m, s in r))
    print(f"{'vérité':22s}   {3.5e-2:.5e}               {3e-4:.5e}")
