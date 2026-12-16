"""Linear regression example of iterative_ensemble_smoother.

« Linear regression with ESMDA » (docs/source/LinearRegression.py):
g(x) = A x, 25 independent coefficients x ~ N(0, 1), 100 observations with
N(0, 1) noise, Ne = 30, α = 5 five times. Same draws as the example
(default_rng(42)).
"""

import numpy as np

NP, NO, NE = 25, 100, 30


def problem():
    """Return (A, x_true, observations, prior X of the example)."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal(size=(NO, NP))
    x_true = np.linspace(-1, 1, num=NP)
    obs = A @ x_true + rng.standard_normal(size=NO)
    X = rng.normal(size=(NP, NE))  # prior of the example (for ies)
    return A, x_true, obs, X
