"""Compare le contournement esmda (« courbe » sur le numéro de cellule) à dageo, lancé comme
dans l'exemple (prior 2D anisotrope écrêté, α = 4 quatre fois, écrêtage après chaque mise à
jour). Trace aussi la corrélation a priori de la cellule centrale dans les deux cas.

    python comparer.py        # après `esmda run config.yaml` ; demande dageo et matplotlib
"""
import contextlib
import io
from pathlib import Path

import numpy as np

from reservoir import DSTD, NX, NY, PERM_MAX, PERM_MIN, exemple, simuler

ICI = Path(__file__).resolve().parent


def dageo_exemple():
    import dageo
    perm_true, perm_prior, data_obs, rng, _ = exemple()

    def restreindre(x):
        np.clip(x, PERM_MIN, PERM_MAX, out=x)
    with contextlib.redirect_stdout(io.StringIO()):
        post, d_post = dageo.esmda(perm_prior, simuler, data_obs, DSTD, alphas=4,
                                   data_prior=simuler(perm_prior), callback_post=restreindre, random=rng)
    return perm_true, perm_prior, post, d_post, data_obs


def ecart(d, obs):
    return np.sqrt((((d - obs) / DSTD) ** 2).mean(1)).mean()


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vrai, prior_d, post_d, dpost_d, obs = dageo_exemple()
    r = ICI / "resultats"
    with np.load(r / "iteration_0" / "parametres.npz") as f:
        prior_e = f["logperm"].reshape(-1, NX, NY, order="F")
    with np.load(r / "iteration_4" / "parametres.npz") as f:
        post_e = f["logperm"].reshape(-1, NX, NY, order="F")
    dpost_e = np.load(r / "iteration_4" / "d.npy")
    rmse = lambda a: np.sqrt(((a.mean(0) - vrai) ** 2).mean())                  # noqa: E731
    print(f"{'':10s}{'écart données (σ)':>20s}{'RMSE moyenne / vérité':>24s}{'écart-type moyen':>20s}")
    print(f"{'prior dageo':12s}{'':>18s}{rmse(prior_d):>24.3f}{prior_d.std(0).mean():>20.3f}")
    print(f"{'prior esmda':12s}{'':>18s}{rmse(prior_e):>24.3f}{prior_e.std(0).mean():>20.3f}")
    print(f"{'post dageo':12s}{ecart(dpost_d, obs):>18.2f}{rmse(post_d):>24.3f}{post_d.std(0).mean():>20.3f}")
    print(f"{'post esmda':12s}{ecart(dpost_e, obs):>18.2f}{rmse(post_e):>24.3f}{post_e.std(0).mean():>20.3f}")

    c = (NX // 2, NY // 2)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, (titre, P) in zip(ax[:2], (("prior de l'exemple (dageo)", prior_d), ("prior esmda (courbe sur n° de cellule)", prior_e))):
        A = P.reshape(P.shape[0], -1, order="F")
        A = (A - A.mean(0)) / A.std(0)
        corr = (A * A[:, c[0] + NX * c[1]][:, None]).mean(0).reshape(NX, NY, order="F")
        im = a.imshow(corr.T, origin="lower", vmin=-0.3, vmax=1, cmap="RdBu_r")
        a.set_title(f"corrélation avec la cellule {c}\n{titre}", fontsize=9)
    fig.colorbar(im, ax=ax[:2])
    for a, (titre, P) in zip(ax[2:], (("moyenne posterior dageo", post_d), ("moyenne posterior esmda", post_e))):
        a.imshow(P.mean(0).T, origin="lower", vmin=2, vmax=4)
        a.set_title(titre, fontsize=9)
    fig.savefig(ICI / "comparaison.png", dpi=100, bbox_inches="tight")
    print(f"Figure : {ICI / 'comparaison.png'}")
