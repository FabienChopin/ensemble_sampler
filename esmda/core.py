"""Une itération ES-MDA (Emerick & Reynolds, 2013), formulée dans l'espace de l'ensemble.

Convention : une ligne = un membre.
    X : (Ne, Nx)  paramètres
    G : (Ne, Nd)  sorties simulées aux instants de mesure
"""
import numpy as np


def esmda_update(X, G, d_obs, r_var, alpha, rng):
    """X + Cxd (Cdd + αR)⁻¹ (D - G), avec D ~ N(d_obs, αR) et R = diag(r_var).

    Calculé par l'identité exacte
        Cxd (Cdd + αR)⁻¹ = ΔXᵀ (S Sᵀ + αI)⁻¹ S R^-1/2,   S = ΔG R^-1/2,
    qui ne résout qu'un système Ne × Ne, quel que soit Nd.
    """
    ne = X.shape[0]
    D = d_obs + np.sqrt(alpha * r_var) * rng.standard_normal(G.shape)
    r_isqrt = 1.0 / np.sqrt(r_var)
    dX = (X - X.mean(0)) / np.sqrt(ne - 1)
    S = (G - G.mean(0)) / np.sqrt(ne - 1) * r_isqrt
    W = np.linalg.solve(S @ S.T + alpha * np.eye(ne), S @ ((D - G) * r_isqrt).T)
    return X + W.T @ dX
