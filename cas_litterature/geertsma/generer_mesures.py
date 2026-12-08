"""mesures/subsidence.txt : numéro du point (abscisse inventée, voir modele.py) et subsidence (m)."""
from pathlib import Path

import numpy as np

from geertsma import mesures

obs, _ = mesures()
np.savetxt(Path(__file__).resolve().parent / "mesures" / "subsidence.txt",
           np.c_[np.arange(obs.size), obs], fmt="%d %.12g",
           header="point  subsidence_m   (grille 21 x 21, x puis y de -3000 à 3000 m ; bruit 0,5 mm)")
print(f"{obs.size} mesures, de {obs.min() * 1000:.2f} à {obs.max() * 1000:.2f} mm")
