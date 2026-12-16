"""Adapter: parametres.npz -> sorties.npz.

« x », a curve of 25 coefficients -> « y » = A x, 100 values; abscissa =
number of the observation, there is no natural one.
"""

import sys
from pathlib import Path

import numpy as np
from probleme import NO, problem

folder = Path(sys.argv[1])
A = problem()[0]
with np.load(folder / "parametres.npz") as p:
    y = p["x"] @ A.T
np.savez(
    folder / "sorties.npz", y=y, **{"y.abscisse": np.arange(NO, dtype=float)}
)
