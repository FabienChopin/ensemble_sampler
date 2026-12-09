"""Adaptateur : parametres.npz (omega, lambda) -> sorties.npz, la trajectoire x sur k = 0 … 2499."""
import sys
from pathlib import Path

import numpy as np

from oscillateur import K, simuler

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    x = simuler(p["omega"], p["lambda"])
np.savez(dossier / "sorties.npz", x=x, **{"x.abscisse": np.arange(K, dtype=float)})
