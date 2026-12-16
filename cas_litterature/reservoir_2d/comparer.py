"""Compare the esmda workaround to dageo, run as in the example.

esmda: « curve » on the cell number. dageo: anisotropic 2D prior clipped,
α = 4 four times, clipping after each update. Also plots the prior
correlation of the central cell in both cases.

    python comparer.py   # after `esmda run config.yaml`;
                         # needs dageo and matplotlib
"""

import contextlib
import io
from pathlib import Path

import numpy as np
from reservoir import DSTD, NX, NY, PERM_MAX, PERM_MIN, example, simulate

HERE = Path(__file__).resolve().parent


def dageo_example():
    """Return truth, prior, posterior, posterior data and measurements."""
    import dageo

    perm_true, perm_prior, data_obs, rng, _ = example()

    def restrict(x):
        np.clip(x, PERM_MIN, PERM_MAX, out=x)

    with contextlib.redirect_stdout(io.StringIO()):
        post, d_post = dageo.esmda(
            perm_prior,
            simulate,
            data_obs,
            DSTD,
            alphas=4,
            data_prior=simulate(perm_prior),
            callback_post=restrict,
            random=rng,
        )
    return perm_true, perm_prior, post, d_post, data_obs


def misfit(d, obs):
    """Return the mean misfit to the measurements, in sigma."""
    return np.sqrt((((d - obs) / DSTD) ** 2).mean(1)).mean()


def _load_field(path):
    with np.load(path) as f:
        return f["logperm"].reshape(-1, NX, NY, order="F")


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth, prior_d, post_d, dpost_d, obs = dageo_example()
    r = HERE / "resultats"
    prior_e = _load_field(r / "iteration_0" / "parametres.npz")
    post_e = _load_field(r / "iteration_4" / "parametres.npz")
    dpost_e = np.load(r / "iteration_4" / "d.npy")

    def rmse(a):
        """Return the RMSE of the mean field against the truth."""
        return np.sqrt(((a.mean(0) - truth) ** 2).mean())

    print(
        f"{'':10s}{'écart données (σ)':>20s}{'RMSE moyenne / vérité':>24s}"
        f"{'écart-type moyen':>20s}"
    )
    for name, field, data in (
        ("prior dageo", prior_d, None),
        ("prior esmda", prior_e, None),
        ("post dageo", post_d, dpost_d),
        ("post esmda", post_e, dpost_e),
    ):
        if data is None:
            data_column = f"{'':>18s}"
        else:
            data_column = f"{misfit(data, obs):>18.2f}"
        print(
            f"{name:12s}{data_column}{rmse(field):>24.3f}"
            f"{field.std(0).mean():>20.3f}"
        )

    c = (NX // 2, NY // 2)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    priors = (
        ("prior de l'exemple (dageo)", prior_d),
        ("prior esmda (courbe sur n° de cellule)", prior_e),
    )
    for a, (title, P) in zip(ax[:2], priors):
        A = P.reshape(P.shape[0], -1, order="F")
        A = (A - A.mean(0)) / A.std(0)
        corr = (
            (A * A[:, c[0] + NX * c[1]][:, None])
            .mean(0)
            .reshape(NX, NY, order="F")
        )
        im = a.imshow(corr.T, origin="lower", vmin=-0.3, vmax=1, cmap="RdBu_r")
        a.set_title(f"corrélation avec la cellule {c}\n{title}", fontsize=9)
    fig.colorbar(im, ax=ax[:2])
    posteriors = (
        ("moyenne posterior dageo", post_d),
        ("moyenne posterior esmda", post_e),
    )
    for a, (title, P) in zip(ax[2:], posteriors):
        a.imshow(P.mean(0).T, origin="lower", vmin=2, vmax=4)
        a.set_title(title, fontsize=9)
    fig.savefig(HERE / "comparaison.png", dpi=100, bbox_inches="tight")
    print(f"Figure : {HERE / 'comparaison.png'}")
