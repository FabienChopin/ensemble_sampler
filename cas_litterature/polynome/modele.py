"""Adapter of the polynomial y = a x² + b x + c.

y is computed at x = 0, 1, …, 8, as in the example.

    python modele.py <folder>

A single series y: the 5 measurements and their sigmas are in mesures/y.txt.
"""

import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
with np.load(folder / "parametres.npz") as p:
    a, b, c = p["a"], p["b"], p["c"]
x = np.arange(9.0)
y = a[:, None] * x**2 + b[:, None] * x + c[:, None]
np.savez(folder / "sorties.npz", y=y, **{"y.abscisse": x})
