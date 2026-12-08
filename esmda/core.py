"""Une itération ES-MDA, notations d'Emerick & Reynolds (2013).

Convention : une ligne = un membre de l'ensemble.
    m     : (Ne, Nm)  paramètres
    d     : (Ne, Nd)  données prédites, d = g(m), aux points de mesure
    d_obs : (Nd,)     données observées
    C_D   : (Nd,)     covariance du bruit de mesure (diagonale)
"""
import numpy as np


def esmda_update(m, d, d_obs, C_D, alpha, rng):
    """m^a = m^f + C_MD (C_DD + α C_D)⁻¹ (d_uc - d^f),   d_uc ~ N(d_obs, α C_D).

    Calculé par l'identité exacte
        C_MD (C_DD + α C_D)⁻¹ = ΔMᵀ (S Sᵀ + αI)⁻¹ S C_D^-1/2,   S = ΔD C_D^-1/2,
    qui ne résout qu'un système Ne × Ne, quel que soit Nd.
    """
    ne = m.shape[0]
    d_uc = d_obs + np.sqrt(alpha * C_D) * rng.standard_normal(d.shape)
    w = 1.0 / np.sqrt(C_D)
    dM = (m - m.mean(0)) / np.sqrt(ne - 1)
    S = (d - d.mean(0)) / np.sqrt(ne - 1) * w
    K = np.linalg.solve(S @ S.T + alpha * np.eye(ne), S @ ((d_uc - d) * w).T)
    return m + K.T @ dM
