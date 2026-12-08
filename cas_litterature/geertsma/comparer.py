"""Compare le posterior d'esmda à :
  - une référence par échantillonnage d'importance depuis le prior uniforme (2e6 tirages ;
    sa taille d'échantillon effective est affichée : elle dit si la référence est fiable) ;
  - dageo, avec le code de l'exemple (prior tiré après le bruit de mesure, même rng ;
    paramètres écrêtés aux bornes après chaque mise à jour ; α = 4 quatre fois).
Seules quelques combinaisons sont identifiables (la subsidence dépend de cm · h · (3 − 4ν)) :
on compare aussi k = cm · h · (3 − 4ν).

    python comparer.py        # après `esmda run config.yaml` ; demande dageo
"""
import contextlib
import io
from pathlib import Path

import numpy as np

from geertsma import BORNES, DSTD, VRAI, mesures, subsidence

ICI = Path(__file__).resolve().parent
NOMS = list(BORNES)
NE = 100


def avec_k(p):
    p = dict(p)
    p["k"] = p["cm"] * p["epaisseur"] * (3 - 4 * p["nu"])
    return p


def importance(n=2_000_000, lot=200_000, graine=7):
    obs, _ = mesures()
    rng = np.random.default_rng(graine)
    tirs, logw = [], []
    for _ in range(n // lot):
        p = {k: rng.uniform(*BORNES[k], lot) for k in NOMS}
        logw.append(-0.5 * (((subsidence(**p) - obs) / DSTD) ** 2).sum(1))
        tirs.append(p)
    logw = np.concatenate(logw)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    p = avec_k({k: np.concatenate([t[k] for t in tirs]) for k in NOMS})
    return {k: (np.sum(w * v), np.sqrt(np.sum(w * (v - np.sum(w * v)) ** 2))) for k, v in p.items()}, 1 / np.sum(w**2)


def dageo_exemple():
    import dageo
    obs, rng = mesures()
    prior = np.column_stack([rng.uniform(*BORNES[k], size=NE) for k in NOMS])
    fwd = lambda P: subsidence(*P.T)                                   # noqa: E731

    def restreindre(P):
        for j, k in enumerate(NOMS):
            P[:, j] = np.clip(P[:, j], *BORNES[k])
    with contextlib.redirect_stdout(io.StringIO()):
        post, _ = dageo.esmda(prior, fwd, obs, DSTD, alphas=4, data_prior=fwd(prior),
                              callback_post=restreindre, random=rng)
    return avec_k({k: post[:, j] for j, k in enumerate(NOMS)})


if __name__ == "__main__":
    with np.load(ICI / "resultats" / "iteration_4" / "parametres.npz") as f:
        e = avec_k({k: f[k] for k in NOMS})
    d = dageo_exemple()
    ref, ess = importance()
    vrai = avec_k({k: np.array(v) for k, v in VRAI.items()})
    print(f"Référence par importance : taille d'échantillon effective {ess:.0f}")
    print(f"{'':12s}{'vérité':>12s}{'référence':>26s}{'esmda':>26s}{'dageo':>26s}")
    for k in NOMS + ["k"]:
        f = (lambda v: f"{v:.4g}")
        print(f"{k:12s}{f(float(vrai[k])):>12s}"
              + "".join(f"{f(m):>14s} ± {f(s):<9s}" for m, s in
                        (ref[k], (e[k].mean(), e[k].std(ddof=1)), (d[k].mean(), d[k].std(ddof=1)))))
