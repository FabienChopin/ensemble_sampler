"""Compare the esmda posterior to the exact posterior and to dageo.

The exact posterior is Bayes rule integrated on a grid; dageo is the
reference implementation of the example. For both variants.

    python comparer.py   # after `esmda run config.yaml` in lineaire/ and
                         # non_lineaire/

Needs dageo for the comparison (not a dependency of esmda).
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR_MEAN, PRIOR_STD, SIGMA, NA = 1.0, 1.0, 1.0, 10


def g(x, beta):
    """Return the model y = x (1 + β x²)."""
    return x * (1 + beta * x**2)


def exact(beta, d_obs):
    """Return the mean and std of p(x | d_obs) ∝ N(x; 1, 1) N(d_obs; g(x), 1).

    On a fine grid.
    """
    x = np.linspace(-8, 10, 400001)
    logp = (
        -0.5 * ((x - PRIOR_MEAN) / PRIOR_STD) ** 2
        - 0.5 * ((d_obs - g(x, beta)) / SIGMA) ** 2
    )
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = (w * x).sum()
    return mean, np.sqrt((w * (x - mean) ** 2).sum())


def dageo_posterior(beta, d_obs, ne, seed):
    """Return the dageo posterior of x, (ne,)."""
    import dageo

    rng = np.random.default_rng([seed, 0])
    prior = rng.normal(PRIOR_MEAN, PRIOR_STD, size=(ne, 1))
    m, _ = dageo.esmda(
        prior,
        lambda x: g(x, beta),
        np.atleast_1d(d_obs),
        SIGMA,
        alphas=NA,
        # Stream distinct from the prior's.
        random=np.random.default_rng([seed, 1]),
    )
    return m[:, 0]


if __name__ == "__main__":
    import contextlib
    import io

    for name, beta in (("lineaire", 0.0), ("non_lineaire", 0.2)):
        d_obs = g(-1.0, beta)
        folder = HERE / name / "resultats" / f"iteration_{NA}"
        with np.load(folder / "parametres.npz") as p:
            x = p["x"]
        with contextlib.redirect_stdout(io.StringIO()):
            xd = dageo_posterior(beta, d_obs, x.size, 1)
        m, s = exact(beta, d_obs)
        print(f"{name:13s} (β = {beta}, d_obs = {d_obs:+.2f}, Ne = {x.size})")
        print(f"  exact        moyenne {m:+.4f}   écart-type {s:.4f}")
        print(
            f"  esmda        moyenne {x.mean():+.4f}   écart-type "
            f"{x.std(ddof=1):.4f}"
        )
        print(
            f"  dageo        moyenne {xd.mean():+.4f}   écart-type "
            f"{xd.std(ddof=1):.4f}"
        )
