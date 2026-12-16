"""Adapter: parametres.npz (T, S scalars) -> sorties.npz.

sorties.npz holds « rabattement », the drawdown at the 120 times.
"""

import sys
from pathlib import Path

import numpy as np
from theis import T_S, drawdown

folder = Path(sys.argv[1])
with np.load(folder / "parametres.npz") as p:
    s = drawdown(p["T"], p["S"])
np.savez(
    folder / "sorties.npz", rabattement=s, **{"rabattement.abscisse": T_S}
)
