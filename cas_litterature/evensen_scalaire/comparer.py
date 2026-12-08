"""Compare le posterior d'esmda au posterior exact (règle de Bayes, intégrée sur une grille)
et à dageo (implémentation de référence de l'exemple), pour les deux variantes.

    python comparer.py        # après `esmda run config.yaml` dans lineaire/ et non_lineaire/

Demande dageo pour la comparaison (pas une dépendance d'esmda).
"""
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
PRIOR_MOY, PRIOR_STD, SIGMA, NA = 1.0, 1.0, 1.0, 10


def g(x, beta):
    return x * (1 + beta * x**2)


def exact(beta, d_obs):
    """Posterior p(x | d_obs) ∝ N(x; 1, 1) N(d_obs; g(x), 1), sur une grille fine."""
    x = np.linspace(-8, 10, 400001)
    logp = -0.5 * ((x - PRIOR_MOY) / PRIOR_STD) ** 2 - 0.5 * ((d_obs - g(x, beta)) / SIGMA) ** 2
    w = np.exp(logp - logp.max())
    w /= w.sum()
    moy = (w * x).sum()
    return moy, np.sqrt((w * (x - moy) ** 2).sum())


def dageo_post(beta, d_obs, ne, seed):
    import dageo
    rng = np.random.default_rng([seed, 0])
    prior = rng.normal(PRIOR_MOY, PRIOR_STD, size=(ne, 1))
    m, _ = dageo.esmda(prior, lambda x: g(x, beta), np.atleast_1d(d_obs), SIGMA, alphas=NA,
                       random=np.random.default_rng([seed, 1]))   # flux distinct de celui du prior
    return m[:, 0]


if __name__ == "__main__":
    import contextlib
    import io
    for nom, beta in (("lineaire", 0.0), ("non_lineaire", 0.2)):
        d_obs = g(-1.0, beta)
        dossier = ICI / nom / "resultats" / f"iteration_{NA}"
        with np.load(dossier / "parametres.npz") as p:
            x = p["x"]
        with contextlib.redirect_stdout(io.StringIO()):
            xd = dageo_post(beta, d_obs, x.size, 1)
        m, s = exact(beta, d_obs)
        print(f"{nom:13s} (β = {beta}, d_obs = {d_obs:+.2f}, Ne = {x.size})")
        print(f"  exact        moyenne {m:+.4f}   écart-type {s:.4f}")
        print(f"  esmda        moyenne {x.mean():+.4f}   écart-type {x.std(ddof=1):.4f}")
        print(f"  dageo        moyenne {xd.mean():+.4f}   écart-type {xd.std(ddof=1):.4f}")
