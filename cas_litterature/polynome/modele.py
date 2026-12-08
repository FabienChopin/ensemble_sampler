"""Adaptateur du polynôme y = a x² + b x + c, évalué en x = 0, 1, …, 8 (comme l'exemple).

    python modele.py <dossier>

esmda n'accepte qu'un sigma par série : chaque mesure est une série (y_0, y_2, …), et la
même courbe calculée est écrite sous chaque nom.
"""
import sys
from pathlib import Path

import numpy as np

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    a, b, c = p["a"], p["b"], p["c"]
x = np.arange(9.0)
y = a[:, None] * x**2 + b[:, None] * x + c[:, None]
sorties = {}
for xo in (0, 2, 4, 6, 8):
    sorties[f"y_{xo}"], sorties[f"y_{xo}.abscisse"] = y, x
np.savez(dossier / "sorties.npz", **sorties)
