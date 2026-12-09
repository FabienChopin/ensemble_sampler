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

    Avec S = ΔD C_D^-1/2 (anomalies des données blanchies, Ne × Nd), deux écritures exactes :
        espace des données :  C_MD (C_DD + α C_D)⁻¹ = ΔMᵀ S (SᵀS + αI)⁻¹ C_D^-1/2   système Nd × Nd
        espace des membres :                       = ΔMᵀ (S Sᵀ + αI)⁻¹ S C_D^-1/2  système Ne × Ne
    On résout le plus petit des deux systèmes.
    """
    ne, nd = d.shape
    w = 1.0 / np.sqrt(C_D)
    R = d_obs + np.sqrt(alpha * C_D) * rng.standard_normal(d.shape)   # d_uc …
    R -= d
    R *= w                                               # … puis innovations blanchies (Ne, Nd), sur place
    dM = (m - m.mean(0)) / np.sqrt(ne - 1)
    S = (d - d.mean(0)) / np.sqrt(ne - 1) * w
    if nd < ne:                                          # Nd × Nd ; jamais de matrice Ne × Ne
        X = np.linalg.solve(S.T @ S + alpha * np.eye(nd), R.T)
        return m + X.T @ (S.T @ dM)
    K = np.linalg.solve(S @ S.T + alpha * np.eye(ne), S @ R.T)
    return m + K.T @ dM
