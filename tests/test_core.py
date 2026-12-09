"""Non-régression du cœur ES-MDA : le cas linéaire-gaussien.

C'est le cas de référence d'ES-MDA (Emerick & Reynolds, 2013, Computers & Geosciences 55,
3-15), avec leurs notations : modèle linéaire d = G m + ε, prior m ~ N(m_pr, C_M), bruit
ε ~ N(0, C_D). Le posterior est gaussien et connu exactement :

    K = C_M Gᵀ (G C_M Gᵀ + C_D)⁻¹,   m_post = m_pr + K (d_obs - G m_pr),   C_M,post = C_M - K G C_M.

Emerick & Reynolds montrent que, dans ce cas, ES-MDA avec Σ 1/α = 1 échantillonne ce posterior
quand Ne → ∞, quel que soit Na : faire Na pas à α = Na revient à assimiler les données une
seule fois. On le vérifie à Ne fini, pour Na = 1, 4 et 10.

Problème : déconvolution 1D. m est une courbe lisse sur 40 points (prior de covariance
gaussienne, de moyenne nulle), observée par 12 moyennes locales bruitées.
"""
import numpy as np
import pytest

from esmda import esmda_update

NE = 2000


def problem():
    nm, nd = 40, 12
    s = np.linspace(0, 1, nm)
    C_M = np.exp(-0.5 * ((s[:, None] - s[None]) / 0.15) ** 2) + 1e-8 * np.eye(nm)
    pts = np.linspace(0.05, 0.95, nd)
    G = np.exp(-0.5 * ((pts[:, None] - s[None]) / 0.05) ** 2)
    G /= G.sum(1, keepdims=True)
    C_D = np.full(nd, 0.05**2)
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(C_M)
    d_obs = G @ (L @ rng.standard_normal(nm)) + np.sqrt(C_D) * rng.standard_normal(nd)
    K = C_M @ G.T @ np.linalg.inv(G @ C_M @ G.T + np.diag(C_D))
    return L, G, d_obs, C_D, K @ d_obs, C_M - K @ G @ C_M


def esmda(alphas, seed=1):
    L, G, d_obs, C_D, _, _ = problem()
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((NE, L.shape[0])) @ L.T
    for alpha in alphas:
        m = esmda_update(m, m @ G.T, d_obs, C_D, alpha, rng)
    return m


@pytest.mark.parametrize("na", [1, 4, 10])
def test_linear_gaussian_posterior_is_exact(na):
    *_, m_post, C_M_post = problem()
    m = esmda([na] * na)
    sd = np.sqrt(np.diag(C_M_post))
    assert np.max(np.abs(m.mean(0) - m_post) / sd) < 0.3            # moyenne à 0,3 σ_post près
    ratio = m.std(0, ddof=1) / sd
    assert 0.93 < ratio.min() and ratio.max() < 1.07                 # écarts-types à 7 % près
    np.testing.assert_allclose(np.corrcoef(m.T), C_M_post / np.outer(sd, sd), atol=0.08)


def test_wrong_alphas_are_detected():
    """Σ 1/α = 4 (α = 1, quatre fois) : les données comptent 4 fois, posterior 2 fois trop étroit."""
    *_, C_M_post = problem()
    ratio = esmda([1, 1, 1, 1]).std(0, ddof=1) / np.sqrt(np.diag(C_M_post))
    assert ratio.mean() < 0.7


@pytest.mark.parametrize("ne, nd", [(50, 300), (300, 50), (60, 60)])     # Ne × Ne, Nd × Nd, égalité
def test_both_formulations_equal_kalman_gain_formula(ne, nd):
    """Les deux écritures d'esmda_update sont exactes : même résultat que C_MD (C_DD + α C_D)⁻¹ (d_uc - d)."""
    rng = np.random.default_rng(3)
    nm, alpha = 7, 2.5
    m = rng.standard_normal((ne, nm))
    d = m @ rng.standard_normal((nm, nd)) + 0.1 * rng.standard_normal((ne, nd))
    d_obs, C_D = rng.standard_normal(nd), rng.uniform(0.5, 2.0, nd)
    new = esmda_update(m, d, d_obs, C_D, alpha, np.random.default_rng(9))
    d_uc = d_obs + np.sqrt(alpha * C_D) * np.random.default_rng(9).standard_normal(d.shape)
    dM, dD = m - m.mean(0), d - d.mean(0)
    C_MD, C_DD = dM.T @ dD / (ne - 1), dD.T @ dD / (ne - 1)
    np.testing.assert_allclose(new, m + (d_uc - d) @ np.linalg.solve(C_DD + alpha * np.diag(C_D), C_MD.T),
                               rtol=1e-8, atol=1e-8)
