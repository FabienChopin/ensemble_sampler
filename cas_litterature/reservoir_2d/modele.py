"""Adapter: parametres.npz -> sorties.npz (« pression » at the 11 times).

« logperm » is a « curve » of 750 values = the cells, Fortran order: cell
(i, j) -> i + 30 j.
"""

import sys
from pathlib import Path

import numpy as np
from reservoir import NX, NY, TIMES, simulate

folder = Path(sys.argv[1])
with np.load(folder / "parametres.npz") as p:
    x = p["logperm"].reshape(-1, NX, NY, order="F")
np.savez(
    folder / "sorties.npz",
    pression=simulate(x),
    **{"pression.abscisse": TIMES},
)
