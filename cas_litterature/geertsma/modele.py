"""Adaptateur : parametres.npz (5 scalaires) -> sorties.npz, « subsidence » aux 441 points.

Les points de mesure forment une grille 2D (x, y) ; une sortie esmda est une courbe sur une
abscisse 1D croissante : on prend le numéro du point (0 … 440) comme abscisse.
"""
import sys
from pathlib import Path

import numpy as np

from geertsma import POINTS, subsidence

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    s = subsidence(p["profondeur"], p["rayon"], p["epaisseur"], p["cm"], p["nu"])
np.savez(dossier / "sorties.npz", subsidence=s, **{"subsidence.abscisse": np.arange(len(POINTS), dtype=float)})
