import numpy as np
import pytest

from esmda.prior import KERNELS, Parameter, Prior, load_reference, sqrt_correlation

t = np.linspace(0, 10, 201)
REF = 300 + 900 * np.exp(-0.5 * ((t - 4) / 1.5) ** 2)


def sample(p, n=20000, seed=0):
    return p.to_physical(p.sample_m(n, np.random.default_rng(seed)))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("law", ["normale", "lognormale"])
def test_band_holds_95_percent(kernel, law):
    p = Parameter("T", law, 0.9 * REF, 1.1 * REF, t, kernel, 2.0)
    X = sample(p)
    inside = ((X >= p.lo) & (X <= p.hi)).mean(0)
    assert np.all(np.abs(inside - 0.954) < 0.01)                    # ±2σ ⇒ 95,4 %
    center = np.sqrt(p.lo * p.hi) if law == "lognormale" else 0.5 * (p.lo + p.hi)
    np.testing.assert_allclose(np.median(X, 0), center, rtol=0.02)


def test_lognormal_always_positive_normal_not():
    assert np.all(sample(Parameter("a", "lognormale", 0.01, 10)) > 0)
    assert np.any(sample(Parameter("a", "normale", 0.01, 10)) < 0)


def test_uniform_is_bounded_and_flat():
    p = Parameter("h", "uniforme", 10, 200, t, "matern32", 2.0)
    X = sample(p, 20000)
    assert X.min() >= 10 and X.max() <= 200
    hist, _ = np.histogram(X[:, 100], bins=10, range=(10, 200))
    np.testing.assert_allclose(hist / hist.mean(), 1, atol=0.08)


def test_scalar():
    p = Parameter("h", "uniforme", 10, 200)
    assert p.size == 1 and p.abscissa is None
    X = sample(p, 1000)
    assert X.shape == (1000, 1) and X.min() >= 10 and X.max() <= 200


@pytest.mark.parametrize("kernel", KERNELS)
def test_sqrt_correlation_is_exact(kernel):
    L = sqrt_correlation(t, 2.0, kernel)
    np.testing.assert_allclose(L @ L.T, KERNELS[kernel](np.abs(t[:, None] - t) / 2.0), atol=1e-12)


def test_long_correlation_gives_nearly_constant_curves():
    X = sample(Parameter("T", "lognormale", 400, 800, t, "gaussien", 1000.0), 50, 1)
    assert np.all(X.std(1) / X.mean(1) < 1e-2)


@pytest.mark.parametrize("law,lo,hi", [
    ("lognormale", 0, 800), ("lognormale", REF - 400, REF + 400),
    ("normale", 800, 400), ("uniforme", 5, 5),
])
def test_bad_band_refused(law, lo, hi):
    with pytest.raises(ValueError, match="Paramètre « T »"):
        Parameter("T", law, lo, hi, t, "gaussien", 2.0)


def test_negative_band_allowed_for_normal_and_uniform():
    for law in ("normale", "uniforme"):
        Parameter("T", law, -5, -1)


def test_prior_stacking_and_save(tmp_path):
    T = np.linspace(300, 1500, 49)
    p = Prior([Parameter("source", "lognormale", 400, 800, t, "gaussien", 2.0),
               Parameter("h", "uniforme", 10, 200),
               Parameter("k", "normale", 1, 2, T, "gaussien", 300.0)])
    assert p.size == 251
    m = p.sample_m(10, np.random.default_rng(2))
    p.save(tmp_path / "p.npz", m)
    with np.load(tmp_path / "p.npz") as f:
        assert sorted(f) == ["h", "k", "k.abscisse", "source", "source.abscisse"]
        assert f["source"].shape == (10, 201) and f["h"].shape == (10,) and f["k"].shape == (10, 49)
        np.testing.assert_array_equal(f["k.abscisse"], T)
        np.testing.assert_allclose(f["h"], p.to_physical(m)["h"])


def test_load_reference(tmp_path):
    f = tmp_path / "ref.txt"
    np.savetxt(f, np.c_[[0, 5, 10], [300, 800, 300]])
    np.testing.assert_allclose(load_reference(f, np.array([0, 2.5, 10])), [300, 550, 300])
    with pytest.raises(ValueError, match="couvrir toute l'abscisse"):
        load_reference(f, np.array([0, 12]))
