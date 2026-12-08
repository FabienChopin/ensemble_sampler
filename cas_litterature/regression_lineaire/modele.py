"""Adaptateur : parametres.npz (« x », courbe de 25 coefficients) -> sorties.npz (« y » = A x,
100 valeurs ; abscisse = numéro de l'observation, il n'y en a pas de naturelle)."""
import sys
from pathlib import Path

import numpy as np

from probleme import NO, probleme

dossier = Path(sys.argv[1])
A = probleme()[0]
with np.load(dossier / "parametres.npz") as p:
    y = p["x"] @ A.T
np.savez(dossier / "sorties.npz", y=y, **{"y.abscisse": np.arange(NO, dtype=float)})
