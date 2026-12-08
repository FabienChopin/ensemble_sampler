"""Simulateur JOUET, pour essayer `esmda run` sans le vrai code Fortran.

Il joue le rôle de « transformation d'entrée + code Fortran + extracteur » :
lit  <dossier>/x_current.npy, <dossier>/../positions.txt et <dossier>/../config.yaml (grilles)
écrit <dossier>/TC.npy  de forme (Ne, N capteurs, 1001 instants).

Modèle (sans prétention physique) : la température au capteur de profondeur y vaut
    300 + (S(t) - 300) · exp(-y / d(t)) + 0.1 · θ1(S(t)),   d(t) = 0.01 · θ0(S(t)) · θ2(S(t)) / 0.4
où S est le terme source et les θ sont évalués à la température S(t).
"""
import sys
from pathlib import Path

import numpy as np
import yaml


def simulate(X, positions, n_t=1001, t_grid=None):
    """X : (Ne, n_t + 3·n_θ) — terme source puis θ0, θ1, θ2 sur la grille de température."""
    if t_grid is None:
        t_grid = np.linspace(300.0, 1500.0, 49)
    N_T, N_THETA, T_GRID = n_t, len(t_grid), t_grid
    if X.shape[1] != N_T + 3 * N_THETA:
        sys.exit(f"simulateur jouet : {X.shape[1]} valeurs par membre, {N_T + 3 * N_THETA} attendues "
                 f"(terme source + 3 courbes θ).")
    S = X[:, :N_T]
    th = [X[:, N_T + i * N_THETA: N_T + (i + 1) * N_THETA] for i in range(3)]
    TC = np.empty((X.shape[0], len(positions), N_T))
    for m in range(X.shape[0]):
        t0, t1, t2 = (np.interp(S[m], T_GRID, th[i][m]) for i in range(3))
        d = 0.01 * t0 * t2 / 0.4
        for k, y in enumerate(positions):
            TC[m, k] = 300 + (S[m] - 300) * np.exp(-y / d) + 0.1 * t1
    return TC


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    X = np.load(folder / "x_current.npy")
    positions = np.atleast_1d(np.loadtxt(folder.parent / "positions.txt"))
    g = yaml.safe_load((folder.parent / "config.yaml").read_text(encoding="utf-8"))["grilles"]
    t_grid = np.linspace(g["temperature"]["min"], g["temperature"]["max"], g["temperature"]["points"])
    np.save(folder / "TC.tmp.npy", simulate(X, positions, g["temps"]["points"], t_grid))
    (folder / "TC.tmp.npy").replace(folder / "TC.npy")      # TC.npy n'existe que s'il est complet
    print(f"  [simulateur jouet] {X.shape[0]} membres simulés -> {folder / 'TC.npy'}")
