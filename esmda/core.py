"""One ES-MDA iteration, in the notation of Emerick & Reynolds (2013).

Convention: one row = one ensemble member.
    m     : (Ne, Nm)  parameters
    d     : (Ne, Nd)  predicted data, d = g(m), at the measurement points
    d_obs : (Nd,)     observed data
    C_D   : (Nd,)     measurement noise covariance (diagonal)
"""

import numpy as np


def esmda_update(m, d, d_obs, C_D, alpha, rng):
    """Update the ensemble: m^a = m^f + C_MD (C_DD + α C_D)⁻¹ (d_uc - d^f).

    The perturbed observations are d_uc ~ N(d_obs, α C_D). With
    S = ΔD C_D^-1/2 (whitened data anomalies, Ne × Nd), two forms are exact:

        data space:    C_MD (C_DD + α C_D)⁻¹
                         = ΔMᵀ S (SᵀS + αI)⁻¹ C_D^-1/2     Nd × Nd system
        member space:    = ΔMᵀ (S Sᵀ + αI)⁻¹ S C_D^-1/2    Ne × Ne system

    The smaller of the two systems is solved.

    Args:
        m: Parameters, (Ne, Nm).
        d: Predicted data, (Ne, Nd).
        d_obs: Observed data, (Nd,).
        C_D: Noise variances, (Nd,).
        alpha: Inflation factor α of this iteration.
        rng: numpy random generator for the perturbations.

    Returns:
        The updated parameters, (Ne, Nm).
    """
    ne, nd = d.shape
    w = 1.0 / np.sqrt(C_D)
    R = d_obs + np.sqrt(alpha * C_D) * rng.standard_normal(d.shape)  # d_uc…
    R -= d
    R *= w  # … then whitened innovations (Ne, Nd), in place
    dM = (m - m.mean(0)) / np.sqrt(ne - 1)
    S = (d - d.mean(0)) / np.sqrt(ne - 1) * w
    if nd < ne:  # Nd × Nd; never an Ne × Ne matrix
        X = np.linalg.solve(S.T @ S + alpha * np.eye(nd), R.T)
        return m + X.T @ (S.T @ dM)
    K = np.linalg.solve(S @ S.T + alpha * np.eye(ne), S @ R.T)
    return m + K.T @ dM
