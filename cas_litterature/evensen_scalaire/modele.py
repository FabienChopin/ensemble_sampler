"""Adapter of Evensen's case (IPAM 2017): y = x (1 + β x²).

    python modele.py <folder> <beta>

Reads parametres.npz (« x », one scalar per run), writes sorties.npz (« y »).
"""

import sys
from pathlib import Path

import numpy as np

folder, beta = Path(sys.argv[1]), float(sys.argv[2])
with np.load(folder / "parametres.npz") as p:
    x = p["x"]
y = x * (1 + beta * x**2)
# Scalar measurement: (Ne,), without abscissa.
np.savez(folder / "sorties.npz", y=y)
