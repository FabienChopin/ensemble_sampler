"""Compare the esmda posterior to the exact posterior and to ies.

Exact: Gauss-linear problem, Kalman formulas. iterative_ensemble_smoother:
code of the example, same seeds.

    python comparer.py   # after `esmda run config.yaml`;
                         # needs iterative_ensemble_smoother
"""

from pathlib import Path

import numpy as np
from generer_mesures import X_OBS, measurements, poly

HERE = Path(__file__).resolve().parent
NE, NA = 200, 5


def exact():
    """Return the exact posterior mean and std of a, b, c."""
    d_obs = np.array([v for v, _, _ in measurements()])
    C_D = np.diag([s**2 for _, s, _ in measurements()])
    G = np.array([[x**2, x, 1.0] for x in X_OBS])
    C_M = np.eye(3)  # a, b, c ~ N(0, 1), zero mean
    K = C_M @ G.T @ np.linalg.inv(G @ C_M @ G.T + C_D)
    return K @ d_obs, np.sqrt(np.diag(C_M - K @ G @ C_M))


def _predict(X, xs):
    return np.array([poly(*X[:, j], xs)[X_OBS] for j in range(NE)]).T


def ies_example():
    """Run the code of the example, draws included.

    rng 12345: measurements, E, prior; seed 42: ESMDA.
    """
    import iterative_ensemble_smoother as ies

    rng = np.random.default_rng(12345)
    obs = [
        (
            rng.normal(loc=1, scale=0.1) * poly(0.5, 1.0, 3.0, x),
            0.1 * poly(0.5, 1.0, 3.0, x),
            x,
        )
        for x in X_OBS
    ]
    value, sd = np.array([o[0] for o in obs]), np.array([o[1] for o in obs])
    R = np.diag(sd**2)
    # E: drawn, unused.
    rng.multivariate_normal(mean=np.zeros(len(R)), cov=R, size=NE)
    X = np.vstack([rng.standard_normal(size=NE) for _ in range(3)])
    xs = np.arange(max(X_OBS) + 1)
    Y = _predict(X, xs)
    smoother = ies.ESMDA(covariance=sd**2, observations=value, seed=42)
    for _ in range(smoother.num_assimilations()):
        smoother.prepare_assimilation(Y=Y, truncation=1.0)
        X = smoother.assimilate_batch(X=X)
        Y = _predict(X, xs)
    return X


if __name__ == "__main__":
    folder = HERE / "resultats" / f"iteration_{NA}"
    with np.load(folder / "parametres.npz") as p:
        E = np.vstack([p[n] for n in "abc"])
    X = ies_example()
    m, s = exact()
    print("        " + "".join(f"{n:>20s}" for n in "abc"))
    for name, mean, std in (
        ("exact", m, s),
        ("esmda", E.mean(1), E.std(1, ddof=1)),
        ("ies", X.mean(1), X.std(1, ddof=1)),
    ):
        cells = (f"   {mu:+7.4f} ± {sd:6.4f}" for mu, sd in zip(mean, std))
        print(f"{name:7s} " + "".join(cells))
    truth = (f"   {v:+7.4f}         " for v in (0.5, 1.0, 3.0))
    print("vérité    " + "".join(truth))
