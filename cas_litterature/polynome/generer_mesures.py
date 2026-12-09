"""Mesures de l'exemple « Fitting a polynomial with Gaussian priors » d'iterative_ensemble_smoother
(docs/source/Polynomial.py), reproduites à l'identique : même graine, même ordre de tirage.

Chaque mesure a son propre écart-type (10 % de la vraie valeur), écrit en dernière colonne
de mesures/y.txt (« sigma: derniere_colonne »).
"""
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
A_T, B_T, C_T, BRUIT = 0.5, 1.0, 3.0, 0.1
X_OBS = [0, 2, 4, 6, 8]


def poly(a, b, c, x):
    return a * x**2 + b * x + c


def mesures():
    rng = np.random.default_rng(12345)
    return [(rng.normal(loc=1, scale=BRUIT) * poly(A_T, B_T, C_T, x), BRUIT * poly(A_T, B_T, C_T, x), x)
            for x in X_OBS]


if __name__ == "__main__":
    lignes = [[x, valeur, sd] for valeur, sd, x in mesures()]
    np.savetxt(ICI / "mesures" / "y.txt", lignes, fmt="%.10g", header="x  y  sigma")
    for x, valeur, sd in lignes:
        print(f"x = {x}  y = {valeur:.6f}  sigma = {sd:.6f}")
