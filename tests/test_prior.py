import numpy as np
import pytest

from esmda.prior import KERNELS, Curve, Prior, load_reference, sqrt_correlation

t = np.linspace(0, 10, 201)
REF = 300 + 900 * np.exp(-0.5 * ((t - 4) / 1.5) ** 2)


@pytest.mark.parametrize("kernel", KERNELS)
def test_band_holds_95_percent_of_positive_values(kernel):
    c = Curve("T", "temps", t, 0.9 * REF, 1.1 * REF, kernel, 2.0)
    X = np.exp(c.sample_u(20000, np.random.default_rng(0)))
    assert np.all(X > 0)
    inside = ((X >= c.lo) & (X <= c.hi)).mean(0)
    assert np.all(np.abs(inside - 0.954) < 0.01)                    # ±2σ en log ⇒ 95,4 %
    np.testing.assert_allclose(np.median(X, 0), np.sqrt(c.lo * c.hi), rtol=0.02)


@pytest.mark.parametrize("kernel", KERNELS)
def test_sqrt_correlation_is_exact(kernel):
    L = sqrt_correlation(t, 2.0, kernel)
    np.testing.assert_allclose(L @ L.T, KERNELS[kernel](np.abs(t[:, None] - t) / 2.0), atol=1e-12)


def test_long_correlation_gives_nearly_constant_curves():
    X = np.exp(Curve("T", "temps", t, 400, 800, "gaussien", 1000.0).sample_u(50, np.random.default_rng(1)))
    assert np.all(X.std(1) / X.mean(1) < 1e-2)


@pytest.mark.parametrize("lo,hi", [(0, 800), (REF - 400, REF + 400), (800, 400)])
def test_bad_band_refused(lo, hi):
    with pytest.raises(ValueError, match="Paramètre « T »"):
        Curve("T", "temps", t, lo, hi, "gaussien", 2.0)


def test_prior_stacking_split_and_layout(tmp_path):
    T = np.linspace(300, 1500, 49)
    p = Prior([Curve("source", "temps", t, 400, 800, "gaussien", 2.0),
               Curve("k", "temperature", T, 1, 2, "gaussien", 300.0)])
    assert p.size == 250
    parts = p.split(p.sample_u(10, np.random.default_rng(2)))
    assert parts["source"].shape == (10, 201) and parts["k"].shape == (10, 49)
    p.write_layout(tmp_path / "p.txt")
    assert (tmp_path / "p.txt").read_text().splitlines()[1:] == ["source temps 0 201", "k temperature 201 49"]


def test_load_reference(tmp_path):
    f = tmp_path / "ref.txt"
    np.savetxt(f, np.c_[[0, 5, 10], [300, 800, 300]])
    np.testing.assert_allclose(load_reference(f, np.array([0, 2.5, 10])), [300, 550, 300])
    with pytest.raises(ValueError, match="couvrir toute la grille"):
        load_reference(f, np.array([0, 12]))
