"""Write the measurements and the true field of the 2D reservoir."""

from pathlib import Path

import numpy as np
from reservoir import TIMES, example

perm_true, _, obs, _, _ = example()
here = Path(__file__).resolve().parent
np.savetxt(
    here / "mesures" / "pression.txt",
    np.c_[TIMES, obs],
    fmt="%.6g %.10g",
    header="temps  pression (cellule 1, 1)",
)
np.save(here / "mesures" / "logperm_vrai.npy", perm_true)
np.savez(
    here / "mesures" / "parametres_vrais.npz",
    logperm=perm_true.ravel(order="F"),
)
print(obs)
