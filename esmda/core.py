"""Cœur de l'algorithme ES-MDA, formulation dans l'espace de l'ensemble (Ne × Ne).

Convention : une ligne = un membre.
    X : (Ne, Nx)  paramètres
    G : (Ne, Nd)  sorties simulées, déjà ramenées aux instants de mesure
"""
import numpy as np


def check_alphas(alphas, tol=1e-3):
    """Vérifie que sum(1/alpha) = 1 et que tous les alpha sont > 0."""
    alphas = np.asarray(alphas, dtype=float)
    if np.any(alphas <= 0):
        raise ValueError(f"Tous les alpha doivent être strictement positifs : {alphas.tolist()}")
    total = np.sum(1.0 / alphas)
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"La somme des 1/alpha doit valoir 1 (actuellement {total:.6g}). "
            f"Exemple valide pour 4 itérations : [4, 4, 4, 4]."
        )
    return alphas


def esmda_update(X, G, d_obs, r_var, alpha, rng):
    """Une itération ES-MDA.

    d_obs : (Nd,)  données observées
    r_var : (Nd,)  variances du bruit de mesure (diagonale de R_eps)
    alpha : facteur d'inflation du bruit pour cette itération

    Identité utilisée (exacte, pas une approximation) :
        Cxd (Cdd + αR)^-1 (D - G) = ΔX (SᵀS + αI)^-1 Sᵀ R^-1/2 (D - G),   S = R^-1/2 ΔG
    Seul un système Ne × Ne est résolu, quel que soit Nd.
    """
    X = np.asarray(X, dtype=float)
    G = np.asarray(G, dtype=float)
    d_obs = np.asarray(d_obs, dtype=float)
    r_var = np.asarray(r_var, dtype=float)
    Ne = X.shape[0]
    if G.shape[0] != Ne:
        raise ValueError(f"X a {Ne} membres mais G en a {G.shape[0]}.")
    if G.shape[1] != d_obs.size or r_var.size != d_obs.size:
        raise ValueError(
            f"Tailles incohérentes : G a {G.shape[1]} données, d_obs {d_obs.size}, R_eps {r_var.size}."
        )

    # données perturbées : D ~ N(d_obs, α R)
    D = d_obs + np.sqrt(alpha * r_var) * rng.standard_normal(G.shape)

    scale = 1.0 / np.sqrt(Ne - 1)
    dX = (X - X.mean(0)) * scale                     # (Ne, Nx)
    r_isqrt = 1.0 / np.sqrt(r_var)
    S = (G - G.mean(0)) * scale * r_isqrt            # (Ne, Nd)
    A = S @ S.T + alpha * np.eye(Ne)                 # (Ne, Ne)
    W = np.linalg.solve(A, S @ ((D - G) * r_isqrt).T)  # (Ne, Ne)
    return X + W.T @ dX
