"""Measurements of an iterative_ensemble_smoother example, reproduced exactly.

« Fitting a polynomial with Gaussian priors » (docs/source/Polynomial.py):
same seed, same order of draws.

Each measurement has its own standard deviation (10% of the true value),
written in the last column of mesures/y.txt (« sigma: derniere_colonne »).
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A_T, B_T, C_T, NOISE = 0.5, 1.0, 3.0, 0.1
X_OBS = [0, 2, 4, 6, 8]


def poly(a, b, c, x):
    """Return a x² + b x + c."""
    return a * x**2 + b * x + c


def measurements():
    """Return [(value, sigma, x)] for each x of X_OBS."""
    rng = np.random.default_rng(12345)
    return [
        (
            rng.normal(loc=1, scale=NOISE) * poly(A_T, B_T, C_T, x),
            NOISE * poly(A_T, B_T, C_T, x),
            x,
        )
        for x in X_OBS
    ]


if __name__ == "__main__":
    rows = [[x, value, sd] for value, sd, x in measurements()]
    np.savetxt(
        HERE / "mesures" / "y.txt", rows, fmt="%.10g", header="x  y  sigma"
    )
    for x, value, sd in rows:
        print(f"x = {x}  y = {value:.6f}  sigma = {sd:.6f}")
