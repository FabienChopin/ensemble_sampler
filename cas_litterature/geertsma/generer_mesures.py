"""Write mesures/subsidence.txt: point number and subsidence (m).

The point number is an invented abscissa, see modele.py.
"""

from pathlib import Path

import numpy as np
from geertsma import measurements

obs, _ = measurements()
np.savetxt(
    Path(__file__).resolve().parent / "mesures" / "subsidence.txt",
    np.c_[np.arange(obs.size), obs],
    fmt="%d %.12g",
    header="point  subsidence_m   (grille 21 x 21, x puis y de -3000 à "
    "3000 m ; bruit 0,5 mm)",
)
print(
    f"{obs.size} mesures, de {obs.min() * 1000:.2f} à "
    f"{obs.max() * 1000:.2f} mm"
)
