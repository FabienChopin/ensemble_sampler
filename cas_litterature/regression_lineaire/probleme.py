"""« Linear regression with ESMDA » d'iterative_ensemble_smoother (docs/source/LinearRegression.py) :
g(x) = A x, 25 coefficients x ~ N(0, 1) indépendants, 100 observations bruitées N(0, 1),
Ne = 30, α = 5 cinq fois. Mêmes tirages que l'exemple (default_rng(42))."""
import numpy as np

NP, NO, NE = 25, 100, 30


def probleme():
    rng = np.random.default_rng(42)
    A = rng.standard_normal(size=(NO, NP))
    x_true = np.linspace(-1, 1, num=NP)
    obs = A @ x_true + rng.standard_normal(size=NO)
    X = rng.normal(size=(NP, NE))                         # prior de l'exemple (pour ies)
    return A, x_true, obs, X
