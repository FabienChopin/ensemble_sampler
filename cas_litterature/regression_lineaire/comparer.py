"""Posterior exact (gauss-linéaire, Kalman) contre esmda et ies (code de l'exemple, Ne = 30).

    python comparer.py        # après `esmda run config.yaml` ; demande iterative_ensemble_smoother
"""
from pathlib import Path

import numpy as np

from probleme import NP, probleme

ICI = Path(__file__).resolve().parent


def exact():
    A, _, obs, _ = probleme()
    K = A.T @ np.linalg.inv(A @ A.T + np.eye(len(obs)))
    return K @ obs, np.sqrt(np.diag(np.eye(NP) - K @ A))


def ies_exemple():
    from iterative_ensemble_smoother import ESMDA
    A, _, obs, X = probleme()
    s = ESMDA(covariance=np.ones(len(obs)), observations=obs, alpha=5, seed=1)
    for _ in s.alpha:
        s.prepare_assimilation(Y=A @ X)
        X = s.assimilate_batch(X=X)
    return X.T


if __name__ == "__main__":
    m, sd = exact()
    with np.load(ICI / "resultats" / "iteration_5" / "parametres.npz") as f:
        e = f["x"]
    i = ies_exemple()
    print(f"{'':8s}{'|moyenne − exacte| / σ_post':>30s}{'écart-type / exact':>26s}")
    print(f"{'':8s}{'moy.':>15s}{'max':>15s}{'moy.':>13s}{'min–max':>13s}")
    for nom, X in (("esmda", e), ("ies", i)):
        z = np.abs(X.mean(0) - m) / sd
        r = X.std(0, ddof=1) / sd
        print(f"{nom:8s}{z.mean():15.2f}{z.max():15.2f}{r.mean():13.2f}{f'{r.min():.2f}–{r.max():.2f}':>13s}")
