"""Compare le posterior d'esmda au posterior exact (règle de Bayes sur une grille ω × λ, prior
uniforme) et à iterative_ensemble_smoother (code de l'exemple : α = [8, 4, 2, 1] ; et α = 4
quatre fois, comme esmda).

    python comparer.py        # après `esmda run config.yaml` ; demande iterative_ensemble_smoother
"""
from pathlib import Path

import numpy as np
from scipy import stats

from oscillateur import K, mesures, simuler

ICI = Path(__file__).resolve().parent
PRIORS = [stats.uniform(loc=0.025, scale=0.02), stats.uniform(loc=0.0002, scale=0.0002)]
NE = 100


def exact(n=301):
    t, v, err = mesures()
    om, la = np.meshgrid(np.linspace(0.025, 0.045, n), np.linspace(0.0002, 0.0004, n), indexing="ij")
    om, la = om.ravel(), la.ravel()
    x_prev, x = np.zeros(om.size), np.ones(om.size)          # x_0, x_1
    pred = np.zeros((om.size, t.size))
    pred[:, t == 1] = 1.0
    for k in range(2, K):
        x_prev, x = x, x * (2 + om**2 - la**2 * x**2) - x_prev
        pred[:, t == k] = x[:, None]
    logl = -0.5 * (((pred - v) / err) ** 2).sum(1)
    w = np.exp(logl - logl.max())
    w /= w.sum()
    return [(np.sum(w * q), np.sqrt(np.sum(w * (q - np.sum(w * q)) ** 2))) for q in (om, la)]


def ies_exemple(alpha):
    """Le code de l'exemple : rng(12345) (mesures, puis prior), ESMDA(seed=42)."""
    import iterative_ensemble_smoother as ies
    rng = np.random.default_rng(12345)
    t, v, err = mesures()
    rng.normal(size=t.size)                                     # le tirage des mesures
    A = rng.standard_normal(size=(2, NE))
    to_prior = lambda A: np.vstack([p.ppf(stats.norm().cdf(a)) for a, p in zip(A, PRIORS)])  # noqa: E731
    smoother = ies.ESMDA(covariance=err**2, observations=v, alpha=alpha, seed=42)
    for _ in range(smoother.num_assimilations()):
        Y = simuler(*to_prior(A))[:, t].T
        smoother.prepare_assimilation(Y=Y, truncation=1.0)
        A = smoother.assimilate_batch(X=A)
    return to_prior(A)


if __name__ == "__main__":
    with np.load(ICI / "resultats" / "iteration_4" / "parametres.npz") as p:
        e = np.vstack([p["omega"], p["lambda"]])
    lignes = [("exact (grille 301²)", exact())]
    lignes.append(("esmda, α = 4 ×4", [(q.mean(), q.std(ddof=1)) for q in e]))
    for nom, a in (("ies, α = [8,4,2,1]", np.array([8, 4, 2, 1])), ("ies, α = 4 ×4", 4)):
        lignes.append((nom, [(q.mean(), q.std(ddof=1)) for q in ies_exemple(a)]))
    print(f"{'':22s}{'omega':>24s}{'lambda':>28s}")
    for nom, r in lignes:
        print(f"{nom:22s}" + "".join(f"   {m:.5e} ± {s:.2e}" for m, s in r))
    print(f"{'vérité':22s}   {3.5e-2:.5e}               {3e-4:.5e}")
