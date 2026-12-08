"""Compare le posterior d'esmda au posterior exact (problème gauss-linéaire : formules de
Kalman) et à iterative_ensemble_smoother (code de l'exemple, mêmes graines).

    python comparer.py        # après `esmda run config.yaml` ; demande iterative_ensemble_smoother
"""
from pathlib import Path

import numpy as np

from generer_mesures import X_OBS, mesures, poly

ICI = Path(__file__).resolve().parent
NE, NA = 200, 5


def exact():
    d_obs = np.array([v for v, _, _ in mesures()])
    C_D = np.diag([s**2 for _, s, _ in mesures()])
    G = np.array([[x**2, x, 1.0] for x in X_OBS])
    C_M = np.eye(3)                                         # a, b, c ~ N(0, 1), moyenne nulle
    K = C_M @ G.T @ np.linalg.inv(G @ C_M @ G.T + C_D)
    return K @ d_obs, np.sqrt(np.diag(C_M - K @ G @ C_M))


def ies_exemple():
    """Le code de l'exemple, tirages compris (rng 12345 : mesures, E, prior ; seed 42 : ESMDA)."""
    import iterative_ensemble_smoother as ies
    rng = np.random.default_rng(12345)
    obs = [(rng.normal(loc=1, scale=0.1) * poly(0.5, 1.0, 3.0, x), 0.1 * poly(0.5, 1.0, 3.0, x), x) for x in X_OBS]
    value, sd = np.array([o[0] for o in obs]), np.array([o[1] for o in obs])
    R = np.diag(sd**2)
    rng.multivariate_normal(mean=np.zeros(len(R)), cov=R, size=NE)          # E : tiré, inutilisé
    X = np.vstack([rng.standard_normal(size=NE) for _ in range(3)])
    xs = np.arange(max(X_OBS) + 1)
    Y = np.array([poly(*X[:, j], xs)[X_OBS] for j in range(NE)]).T
    smoother = ies.ESMDA(covariance=sd**2, observations=value, seed=42)
    for _ in range(smoother.num_assimilations()):
        smoother.prepare_assimilation(Y=Y, truncation=1.0)
        X = smoother.assimilate_batch(X=X)
        Y = np.array([poly(*X[:, j], xs)[X_OBS] for j in range(NE)]).T
    return X


if __name__ == "__main__":
    with np.load(ICI / "resultats" / f"iteration_{NA}" / "parametres.npz") as p:
        E = np.vstack([p[n] for n in "abc"])
    X = ies_exemple()
    m, s = exact()
    print("        " + "".join(f"{n:>20s}" for n in "abc"))
    for nom, moy, std in (("exact", m, s), ("esmda", E.mean(1), E.std(1, ddof=1)),
                          ("ies", X.mean(1), X.std(1, ddof=1))):
        print(f"{nom:7s} " + "".join(f"   {mu:+7.4f} ± {sd:6.4f}" for mu, sd in zip(moy, std)))
    print("vérité    " + "".join(f"   {v:+7.4f}         " for v in (0.5, 1.0, 3.0)))
