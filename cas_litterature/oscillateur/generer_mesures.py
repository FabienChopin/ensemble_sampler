"""Write mesures/x.txt: the 50 measurements of the example.

The last column is the standard deviation of each (max(5, 0.2 |x|)): a
single series, « sigma: derniere_colonne ».
"""

from pathlib import Path

import numpy as np
from oscillateur import measurements

HERE = Path(__file__).resolve().parent

t, v, err = measurements()
np.savetxt(
    HERE / "mesures" / "x.txt",
    np.c_[t, v, err],
    fmt="%.12g",
    header="k  x  sigma",
)
print(
    f"{len(t)} mesures, sigma de {err.min():.3g} à {err.max():.3g} "
    f"-> mesures/x.txt"
)
