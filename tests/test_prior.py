import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esmda.prior import (  # noqa: E402
    Prior, around_reference_abs, around_reference_percent, between, load_reference,
)

t = np.linspace(0, 10, 201)
REF = 300 + 900 * np.exp(-0.5 * ((t - 4) / 1.5) ** 2)


@pytest.mark.parametrize("kernel", ["gaussien", "matern52", "matern32", "exponentiel"])
@pytest.mark.parametrize("make", [
    lambda: between("T", t, 400, 800, 2.0, "gaussien"),
    lambda: around_reference_percent("T", t, REF, 10, 2.0, "gaussien"),
    lambda: around_reference_abs("T", t, REF, 250, 2.0, "gaussien"),
])
def test_band_holds_95_percent_and_positive(make, kernel):
    c = make()
    c = type(c)(c.name, c.grid, c.lo, c.hi, c.corr_length, kernel)
    X = np.exp(c.sample_u(20000, np.random.default_rng(0)))
    assert np.all(X > 0)
    inside = ((X >= c.lo) & (X <= c.hi)).mean(0)
    assert np.all(np.abs(inside - 0.954) < 0.01)          # ±2σ ⇒ 95,4 %
    np.testing.assert_allclose(np.median(X, 0), np.sqrt(c.lo * c.hi), rtol=0.02)


def test_long_correlation_gives_nearly_constant_curves():
    c = between("T", t, 400, 800, 1000.0, "gaussien")
    X = np.exp(c.sample_u(50, np.random.default_rng(1)))
    assert np.all(X.std(1) / X.mean(1) < 1e-2)


def test_lower_edge_not_positive_is_refused():
    with pytest.raises(ValueError, match="strictement positif"):
        around_reference_abs("T", t, REF, 400, 2.0, "gaussien")          # REF descend à ~300
    with pytest.raises(ValueError, match="strictement positif"):
        between("T", t, 0, 800, 2.0, "gaussien")
    with pytest.raises(ValueError, match="strictement positif"):
        around_reference_percent("T", t, REF, 100, 2.0, "gaussien")


def test_bad_band_and_corr_length_refused():
    with pytest.raises(ValueError):
        between("T", t, 800, 400, 2.0, "gaussien")
    with pytest.raises(ValueError):
        between("T", t, 400, 800, 0.0, "gaussien")


def test_load_reference(tmp_path):
    f = tmp_path / "ref.txt"
    np.savetxt(f, np.c_[[0, 5, 10], [300, 800, 300]])
    np.testing.assert_allclose(load_reference(f, [0, 2.5, 10]), [300, 550, 300])
    with pytest.raises(ValueError, match="couvrir toute la grille"):
        load_reference(f, [0, 12])


def test_prior_stacking_and_split():
    Tgrid = np.linspace(300, 1500, 49)
    p = Prior([
        between("source", np.linspace(0, 10, 1001), 400, 800, 2.0, "gaussien"),
        between("theta_0", Tgrid, 1, 2, 300.0, "gaussien"),
        between("theta_1", Tgrid, 1, 2, 300.0, "gaussien"),
        between("theta_2", Tgrid, 1, 2, 300.0, "gaussien"),
    ])
    assert p.size == 1148
    U = p.sample_u(10, np.random.default_rng(2))
    parts = p.split(Prior.to_physical(U))
    assert parts["source"].shape == (10, 1001) and parts["theta_2"].shape == (10, 49)
    with pytest.raises(ValueError, match="double"):
        Prior([between("a", t, 1, 2, 1.0, "gaussien"), between("a", t, 1, 2, 1.0, "gaussien")])


def test_unknown_kernel_refused():
    with pytest.raises(ValueError, match="noyau"):
        between("T", t, 400, 800, 2.0, "cubique")


@pytest.mark.parametrize("kernel", ["gaussien", "matern52", "matern32", "exponentiel"])
def test_sqrt_correlation_is_exact(kernel):
    from esmda.prior import correlation_matrix, sqrt_correlation
    g = np.linspace(0, 10, 1001)
    L = sqrt_correlation(g, 2.0, kernel)
    np.testing.assert_allclose(L @ L.T, correlation_matrix(g, 2.0, kernel), atol=1e-12)
