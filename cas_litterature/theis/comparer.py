"""Posterior exact (règle de Bayes sur une grille du support du prior uniforme) contre esmda.

    python comparer.py        # après `esmda run config.yaml`
"""
from pathlib import Path

import numpy as np

from theis import VRAI, rabattement

ICI = Path(__file__).resolve().parent


def exact(n=1201, fenetre=None):
    """Grille n × n sur le support du prior, puis (fenetre) sur moyenne ± 10 écarts-types : le
    prior est uniforme, le posterior est négligeable hors de cette fenêtre."""
    d = np.loadtxt(ICI / "mesures" / "rabattement.txt")[:, 1]
    bornes = fenetre or {"T": (1e-5, 1e-3), "S": (1e-6, 1e-5)}
    T, S = np.meshgrid(np.linspace(*bornes["T"], n), np.linspace(*bornes["S"], n), indexing="ij")
    T, S = T.ravel(), S.ravel()
    logl = np.concatenate([-0.5 * (((rabattement(T[i:i + 200000], S[i:i + 200000]) - d) / 1e-3) ** 2).sum(1)
                           for i in range(0, T.size, 200000)])
    w = np.exp(logl - logl.max())
    w /= w.sum()
    return {k: (np.sum(w * v), np.sqrt(np.sum(w * (v - np.sum(w * v)) ** 2))) for k, v in (("T", T), ("S", S))}


if __name__ == "__main__":
    ref = exact()
    ref = exact(fenetre={k: (max(m - 10 * sd, lo), min(m + 10 * sd, hi)) for (k, (m, sd)), (lo, hi)
                         in zip(ref.items(), ((1e-5, 1e-3), (1e-6, 1e-5)))})
    with np.load(ICI / "resultats" / "iteration_4" / "parametres.npz") as f:
        e = {k: f[k] for k in ("T", "S")}
    for k in ("T", "S"):
        print(f"{k}  vérité {VRAI[k]:.4e}   exact {ref[k][0]:.4e} ± {ref[k][1]:.2e}   "
              f"esmda {e[k].mean():.4e} ± {e[k].std(ddof=1):.2e}")
