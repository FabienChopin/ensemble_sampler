"""Adapter: parametres.npz (omega, lambda) -> sorties.npz.

sorties.npz holds the trajectory x, for k = 0 … 2499.
"""

import sys
from pathlib import Path

import numpy as np
from oscillateur import K, simulate

folder = Path(sys.argv[1])
with np.load(folder / "parametres.npz") as p:
    x = simulate(p["omega"], p["lambda"])
np.savez(
    folder / "sorties.npz", x=x, **{"x.abscisse": np.arange(K, dtype=float)}
)
