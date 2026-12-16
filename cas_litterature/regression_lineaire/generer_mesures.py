"""Write mesures/y.txt and the true parameters."""

from pathlib import Path

import numpy as np
from probleme import problem

A, x_true, obs, _ = problem()
here = Path(__file__).resolve().parent
np.savetxt(
    here / "mesures" / "y.txt",
    np.c_[np.arange(obs.size), obs],
    fmt="%d %.12g",
    header="observation  y",
)
np.savez(here / "mesures" / "parametres_vrais.npz", x=x_true)
