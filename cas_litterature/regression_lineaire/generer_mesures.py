from pathlib import Path

import numpy as np

from probleme import probleme

A, x_true, obs, _ = probleme()
ici = Path(__file__).resolve().parent
np.savetxt(ici / "mesures" / "y.txt", np.c_[np.arange(obs.size), obs], fmt="%d %.12g", header="observation  y")
np.savez(ici / "mesures" / "parametres_vrais.npz", x=x_true)
