"""Écrit mesures/x.txt : les 50 mesures de l'exemple, avec en dernière colonne l'écart-type
propre à chacune (max(5, 0,2 |x|)) : une seule série, « sigma: derniere_colonne ».
"""
from pathlib import Path

import numpy as np

from oscillateur import mesures

ICI = Path(__file__).resolve().parent

t, v, err = mesures()
np.savetxt(ICI / "mesures" / "x.txt", np.c_[t, v, err], fmt="%.12g", header="k  x  sigma")
print(f"{len(t)} mesures, sigma de {err.min():.3g} à {err.max():.3g} -> mesures/x.txt")
