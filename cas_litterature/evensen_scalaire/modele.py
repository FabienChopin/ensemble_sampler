"""Adaptateur du cas d'Evensen (IPAM 2017) : y = x (1 + β x²).

    python modele.py <dossier> <beta>

Lit parametres.npz (« x », un scalaire par calcul), écrit sorties.npz (« y »).
"""
import sys
from pathlib import Path

import numpy as np

dossier, beta = Path(sys.argv[1]), float(sys.argv[2])
with np.load(dossier / "parametres.npz") as p:
    x = p["x"]
y = x * (1 + beta * x**2)
np.savez(dossier / "sorties.npz", y=y)                # mesure scalaire : (Ne,), sans abscisse
