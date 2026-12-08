"""Non-régression du cœur ES-MDA : le cas linéaire-gaussien.

C'est le cas de référence d'ES-MDA (Emerick & Reynolds, 2013, Computers & Geosciences 55,
3-15) : pour un modèle linéaire d = H x + ε, un prior x ~ N(m, P) et un bruit ε ~ N(0, R),
le posterior est gaussien et connu exactement (filtre de Kalman) :

    K = P Hᵀ (H P Hᵀ + R)⁻¹,   m_post = m + K (d - H m),   P_post = P - K H P.

Emerick & Reynolds montrent que, dans ce cas, ES-MDA avec Σ 1/α = 1 échantillonne ce posterior
quand Ne → ∞, quel que soit le nombre d'itérations Na : faire Na pas à α = Na revient à
assimiler les données une seule fois. On le vérifie à Ne fini, pour Na = 1, 4 et 10.

Problème : déconvolution 1D. x est une courbe lisse sur 40 points (prior de covariance
gaussienne), observée par 12 moyennes locales bruitées.
"""
import numpy as np
import pytest

from esmda import esmda_update

NE = 2000


def problem():
    nx, nd = 40, 12
    s = np.linspace(0, 1, nx)
    P = np.exp(-0.5 * ((s[:, None] - s[None]) / 0.15) ** 2) + 1e-8 * np.eye(nx)
    pts = np.linspace(0.05, 0.95, nd)
    H = np.exp(-0.5 * ((pts[:, None] - s[None]) / 0.05) ** 2)
    H /= H.sum(1, keepdims=True)
    r = np.full(nd, 0.05**2)
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(P)
    d = H @ (L @ rng.standard_normal(nx)) + np.sqrt(r) * rng.standard_normal(nd)
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + np.diag(r))
    return L, H, d, r, K @ d, P - K @ H @ P          # prior de moyenne nulle


def esmda(alphas, seed=1):
    L, H, d, r, _, _ = problem()
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((NE, L.shape[0])) @ L.T
    for a in alphas:
        X = esmda_update(X, X @ H.T, d, r, a, rng)
    return X


@pytest.mark.parametrize("na", [1, 4, 10])
def test_linear_gaussian_posterior_is_exact(na):
    *_, m_post, P_post = problem()
    X = esmda([na] * na)
    sd = np.sqrt(np.diag(P_post))
    assert np.max(np.abs(X.mean(0) - m_post) / sd) < 0.3            # moyenne à 0,3 σ_post près
    ratio = X.std(0, ddof=1) / sd
    assert 0.93 < ratio.min() and ratio.max() < 1.07                 # écarts-types à 7 % près
    corr = np.corrcoef(X.T)
    np.testing.assert_allclose(corr, P_post / np.outer(sd, sd), atol=0.08)


def test_wrong_alphas_are_detected():
    """Σ 1/α = 4 (α = 1, quatre fois) : les données comptent 4 fois, posterior 2 fois trop étroit."""
    *_, P_post = problem()
    ratio = esmda([1, 1, 1, 1]).std(0, ddof=1) / np.sqrt(np.diag(P_post))
    assert ratio.mean() < 0.7


def test_ensemble_space_formula_equals_kalman_gain_formula():
    """L'identité utilisée par esmda_update est exacte : même résultat que Cxd (Cdd + αR)⁻¹ (D - G)."""
    rng = np.random.default_rng(3)
    ne, nx, nd, alpha = 50, 7, 300, 2.5
    X = rng.standard_normal((ne, nx))
    G = X @ rng.standard_normal((nx, nd)) + 0.1 * rng.standard_normal((ne, nd))
    d, r = rng.standard_normal(nd), rng.uniform(0.5, 2.0, nd)
    new = esmda_update(X, G, d, r, alpha, np.random.default_rng(9))
    D = d + np.sqrt(alpha * r) * np.random.default_rng(9).standard_normal(G.shape)
    dX, dG = X - X.mean(0), G - G.mean(0)
    K = (dX.T @ dG) @ np.linalg.inv(dG.T @ dG + (ne - 1) * alpha * np.diag(r))
    np.testing.assert_allclose(new, X + (D - G) @ K.T, rtol=1e-8, atol=1e-8)
