"""Exact posterior (Gauss-linear, Kalman) against esmda and ies.

ies: code of the example, Ne = 30.

    python comparer.py   # after `esmda run config.yaml`;
                         # needs iterative_ensemble_smoother
"""

from pathlib import Path

import numpy as np
from probleme import NP, problem

HERE = Path(__file__).resolve().parent


def exact():
    """Return the exact posterior mean and std of x."""
    A, _, obs, _ = problem()
    K = A.T @ np.linalg.inv(A @ A.T + np.eye(len(obs)))
    return K @ obs, np.sqrt(np.diag(np.eye(NP) - K @ A))


def ies_example():
    """Return the ies posterior, (Ne, NP)."""
    from iterative_ensemble_smoother import ESMDA

    A, _, obs, X = problem()
    s = ESMDA(covariance=np.ones(len(obs)), observations=obs, alpha=5, seed=1)
    for _ in s.alpha:
        s.prepare_assimilation(Y=A @ X)
        X = s.assimilate_batch(X=X)
    return X.T


if __name__ == "__main__":
    m, sd = exact()
    with np.load(HERE / "resultats" / "iteration_5" / "parametres.npz") as f:
        e = f["x"]
    i = ies_example()
    print(
        f"{'':8s}{'|moyenne − exacte| / σ_post':>30s}"
        f"{'écart-type / exact':>26s}"
    )
    print(f"{'':8s}{'moy.':>15s}{'max':>15s}{'moy.':>13s}{'min–max':>13s}")
    for name, X in (("esmda", e), ("ies", i)):
        z = np.abs(X.mean(0) - m) / sd
        r = X.std(0, ddof=1) / sd
        span = f"{r.min():.2f}–{r.max():.2f}"
        print(
            f"{name:8s}{z.mean():15.2f}{z.max():15.2f}{r.mean():13.2f}"
            f"{span:>13s}"
        )
