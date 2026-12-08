"""Adaptateur : parametres.npz (« logperm », une « courbe » de 750 valeurs = les cellules,
ordre Fortran : cellule (i, j) -> i + 30 j) -> sorties.npz (« pression » aux 11 instants)."""
import sys
from pathlib import Path

import numpy as np

from reservoir import NX, NY, TEMPS, simuler

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    x = p["logperm"].reshape(-1, NX, NY, order="F")
np.savez(dossier / "sorties.npz", pression=simuler(x), **{"pression.abscisse": TEMPS})
