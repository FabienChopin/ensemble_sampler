"""Adaptateur : parametres.npz (T, S scalaires) -> sorties.npz (« rabattement » aux 120 instants)."""
import sys
from pathlib import Path

import numpy as np

from theis import T_S, rabattement

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    s = rabattement(p["T"], p["S"])
np.savez(dossier / "sorties.npz", rabattement=s, **{"rabattement.abscisse": T_S})
