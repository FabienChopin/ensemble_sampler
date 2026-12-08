"""Adaptateur : parametres.npz (omega, lambda) -> sorties.npz, la trajectoire sous chacun des
50 noms de série x_00 … x_49 (esmda : un sigma par série, donc une série par mesure)."""
import sys
from pathlib import Path

import numpy as np

from oscillateur import K, NOBS, simuler

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    x = simuler(p["omega"], p["lambda"])
k = np.arange(K, dtype=float)
sorties = {}
for i in range(K // NOBS):
    sorties[f"x_{i:02d}"], sorties[f"x_{i:02d}.abscisse"] = x, k
np.savez(dossier / "sorties.npz", **sorties)
