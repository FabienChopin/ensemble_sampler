"""Anharmonic oscillator of an iterative_ensemble_smoother example.

« Estimating parameters of an anharmonic oscillator »
(docs/source/Oscillator.py), after Asch, Bocquet & Nodet, § 6.3.4:
x_{k+1} = x_k (2 + ω² − λ² x_k²) − x_{k−1}, x_0 = 0, x_1 = 1, k < 2500.
"""

import numpy as np

K = 2500
OMEGA_T, LAMBDA_T = 3.5e-2, 3e-4
NOBS = 50


def simulate(omega, lmbda, k=K):
    """Return the trajectories (n, k) for omega, lmbda of shape (n,)."""
    omega, lmbda = np.atleast_1d(omega), np.atleast_1d(lmbda)
    x = np.zeros((omega.size, k))
    x[:, 1] = 1.0
    for j in range(2, k):
        x[:, j] = (
            x[:, j - 1] * (2 + omega**2 - lmbda**2 * x[:, j - 1] ** 2)
            - x[:, j - 2]
        )
    return x


def measurements():
    """Return (t, values, sigma), with the same draws as the example.

    rng(12345), first draw = the measurements.
    """
    rng = np.random.default_rng(12345)
    x = simulate(OMEGA_T, LAMBDA_T)[0]
    t = np.arange(K // NOBS) * NOBS
    err = np.maximum(5, 0.2 * np.abs(x[t]))
    return t, rng.normal(loc=x[t], scale=err), err
