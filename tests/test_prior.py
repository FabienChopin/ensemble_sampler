import numpy as np
import pytest

from esmda.prior import KERNELS, LAWS, Z95, Parameter, Prior, load_reference, sqrt_correlation

t = np.linspace(0, 10, 201)
REF = 300 + 900 * np.exp(-0.5 * ((t - 4) / 1.5) ** 2)


@pytest.mark.parametrize("law", LAWS)
def test_law_maps_m_to_the_band(law):
    """m = ±Z95 donne les bords de la bande (normale, lognormale) ; m très grand, les bornes (uniforme)."""
    lo, hi = np.array([-2.0, 300.0]) if law != "lognormale" else np.array([0.5, 300.0]), np.array([4.0, 900.0])
    x = lambda m: LAWS[law](lo, hi, np.full(2, float(m)))           # noqa: E731
    if law == "uniforme":
        np.testing.assert_allclose([x(-40), x(0), x(40)], [lo, (lo + hi) / 2, hi], rtol=1e-12)
    else:
        mid = np.sqrt(lo * hi) if law == "lognormale" else (lo + hi) / 2
        np.testing.assert_allclose([x(-Z95), x(0), x(Z95)], [lo, mid, hi], rtol=1e-12)


@pytest.mark.parametrize("kernel", KERNELS)
def test_sqrt_correlation_is_exact(kernel):
    L = sqrt_correlation(t, 2.0, kernel)
    np.testing.assert_allclose(L @ L.T, KERNELS[kernel](np.abs(t[:, None] - t) / 2.0), atol=1e-12)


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


def test_prior_stacking_and_named_values():
    T = np.linspace(300, 1500, 49)
    p = Prior([Parameter("source", "lognormale", 400, 800, t, "gaussien", 2.0),
               Parameter("h", "uniforme", 10, 200),
               Parameter("k", "normale", 1, 2, T, "gaussien", 300.0)])
    assert p.size == 251
    f = p.to_physical(p.sample_m(10, np.random.default_rng(2)))
    assert list(f) == ["source", "source.abscisse", "h", "k", "k.abscisse"]
    assert f["source"].shape == (10, 201) and f["h"].shape == (10,) and f["k"].shape == (10, 49)
    np.testing.assert_array_equal(f["k.abscisse"], T)


def test_load_reference(tmp_path):
    f = tmp_path / "ref.txt"
    np.savetxt(f, np.c_[[0, 5, 10], [300, 800, 300]])
    np.testing.assert_allclose(load_reference(f, np.array([0, 2.5, 10])), [300, 550, 300])
    with pytest.raises(ValueError, match="couvrir toute l'abscisse"):
        load_reference(f, np.array([0, 12]))
