"""Adaptateur du polynôme y = a x² + b x + c, évalué en x = 0, 1, …, 8 (comme l'exemple).

    python modele.py <dossier>

Une seule série y : les 5 mesures et leurs sigmas sont dans mesures/y.txt.
"""
import sys
from pathlib import Path

import numpy as np

dossier = Path(sys.argv[1])
with np.load(dossier / "parametres.npz") as p:
    a, b, c = p["a"], p["b"], p["c"]
x = np.arange(9.0)
y = a[:, None] * x**2 + b[:, None] * x + c[:, None]
np.savez(dossier / "sorties.npz", y=y, **{"y.abscisse": x})
