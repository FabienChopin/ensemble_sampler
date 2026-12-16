"""Adapter: parametres.npz (5 scalars) -> sorties.npz.

sorties.npz holds « subsidence » at the 441 points. The measurement points
form a 2D grid (x, y), but an esmda output is a curve on an increasing 1D
abscissa: the point number (0 … 440) is used as the abscissa.
"""

import sys
from pathlib import Path

import numpy as np
from geertsma import POINTS, subsidence

folder = Path(sys.argv[1])
with np.load(folder / "parametres.npz") as p:
    s = subsidence(
        p["profondeur"], p["rayon"], p["epaisseur"], p["cm"], p["nu"]
    )
np.savez(
    folder / "sorties.npz",
    subsidence=s,
    **{"subsidence.abscisse": np.arange(len(POINTS), dtype=float)},
)
