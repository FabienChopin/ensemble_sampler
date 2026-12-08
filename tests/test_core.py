import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import test_3gauss as t3  # noqa: E402
from esmda import check_alphas, esmda_update  # noqa: E402


def run_new(Ne, Na, seed):
    rng = np.random.default_rng(seed)
    t3.rng = rng
    X = t3.sample_prior(Ne)
    for a in check_alphas([Na] * Na):
        X = esmda_update(X, t3.g(X), t3.d_obs, np.ones(2), a, rng)
    return X


def run_reference(Ne, Na, seed):
    t3.rng = np.random.default_rng(seed)
    return t3.es_mda(Ne, Na)


@pytest.mark.parametrize("Ne,Na", [(200, 1), (500, 4), (2000, 4)])
def test_matches_reference_es_mda(Ne, Na):
    """La formulation Ne-space donne le même résultat que la formule Nd × Nd."""
    np.testing.assert_allclose(run_new(Ne, Na, 1), run_reference(Ne, Na, 1), rtol=1e-9, atol=1e-9)


def test_large_nd_matches_direct_formula():
    """Cas Nd > Ne avec R non uniforme : comparaison à la formule directe."""
    rng = np.random.default_rng(3)
    Ne, Nx, Nd, alpha = 50, 7, 300, 2.5
    X = rng.standard_normal((Ne, Nx))
    G = X @ rng.standard_normal((Nx, Nd)) + 0.1 * rng.standard_normal((Ne, Nd))
    d_obs = rng.standard_normal(Nd)
    r_var = rng.uniform(0.5, 2.0, Nd)

    new = esmda_update(X, G, d_obs, r_var, alpha, np.random.default_rng(9))

    D = d_obs + np.sqrt(alpha * r_var) * np.random.default_rng(9).standard_normal(G.shape)
    Xa, Ga = X - X.mean(0), G - G.mean(0)
    K = (Xa.T @ Ga / (Ne - 1)) @ np.linalg.inv(Ga.T @ Ga / (Ne - 1) + alpha * np.diag(r_var))
    ref = X + (D - G) @ K.T
    np.testing.assert_allclose(new, ref, rtol=1e-8, atol=1e-8)


def test_check_alphas():
    check_alphas([4, 4, 4, 4])
    check_alphas([9.333, 7, 4, 2])  # schéma classique d'Emerick
    with pytest.raises(ValueError):
        check_alphas([0.25] * 4)
