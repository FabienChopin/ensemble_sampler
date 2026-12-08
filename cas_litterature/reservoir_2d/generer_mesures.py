from pathlib import Path

import numpy as np

from reservoir import TEMPS, exemple

perm_true, _, obs, _, _ = exemple()
ici = Path(__file__).resolve().parent
np.savetxt(ici / "mesures" / "pression.txt", np.c_[TEMPS, obs], fmt="%.6g %.10g", header="temps  pression (cellule 1, 1)")
np.save(ici / "mesures" / "logperm_vrai.npy", perm_true)
np.savez(ici / "mesures" / "parametres_vrais.npz", logperm=perm_true.ravel(order="F"))
print(obs)
