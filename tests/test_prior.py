"""Prior: distributions (Gaussian m -> physical value), kernels, refused bands.

Expected values come from the definitions: 95% of a normal distribution lies
within ±Z95 with Z95 = 1.959963984540054 (97.5% quantile); kernels from
Rasmussen & Williams (2006), § 4.2.
"""

import numpy as np
import pytest

from esmda.prior import Parameter, Prior, sqrt_correlation

Z95 = 1.959963984540054


@pytest.mark.parametrize(
    "distribution, lo, hi, expected",
    [
        # middle, and the edges of the band at ±Z95
        ("normale", 2.0, 6.0, [2.0, 4.0, 6.0]),
        # negative band accepted
        ("normale", -6.0, -2.0, [-6.0, -4.0, -2.0]),
        # geometric middle
        ("lognormale", 2.0, 50.0, [2.0, 10.0, 50.0]),
        # Φ(±Z95) = 2.5% and 97.5%
        ("uniforme", 0.0, 10.0, [0.25, 5.0, 9.75]),
        ("uniforme", -10.0, 0.0, [-9.75, -5.0, -0.25]),
    ],
    ids=[
        "normal",
        "normal negative",
        "lognormal",
        "uniform",
        "uniform negative",
    ],
)
def test_law_maps_m_to_the_band(distribution, lo, hi, expected):
    p = Parameter("x", distribution, lo, hi)

    x = p.to_physical(np.array([[-Z95], [0.0], [Z95]]))

    # Rounding of exp, ndtr.
    np.testing.assert_allclose(x[:, 0], expected, rtol=1e-12)


def test_lognormal_value_stays_positive_for_any_m():
    """A lognormal value stays > 0 whatever the ES-MDA update (m unbounded)."""
    p = Parameter("x", "lognormale", 1.0, 10.0)

    x = p.to_physical(np.array([[-40.0]]))[0, 0]

    assert x > 0.0


@pytest.mark.parametrize("m", [-40.0, 40.0], ids=["far below", "far above"])
def test_uniform_value_stays_within_its_bounds_for_any_m(m):
    p = Parameter("x", "uniforme", 0.0, 10.0)

    x = p.to_physical(np.array([[m]]))[0, 0]

    assert 0.0 <= x <= 10.0


@pytest.mark.parametrize(
    "kernel, c",
    [
        ("gaussien", 0.32465246735834974),  # exp(-h²/2)
        ("exponentiel", 0.22313016014842982),  # exp(-h)
        ("matern32", 0.26775660686440933),  # (1 + √3 h) exp(-√3 h)
        ("matern52", 0.2831632713397992),  # (1 + √5 h + 5h²/3) exp(-√5 h)
    ],
    ids=["gaussian", "exponential", "matern32", "matern52"],
)
def test_kernel_correlation_at_one_and_a_half_correlation_lengths(kernel, c):
    """Two points 1.5 ℓ apart (ℓ = 4): correlation of the kernel at h = 1.5."""
    L = sqrt_correlation(np.array([0.0, 6.0]), 4.0, kernel)

    np.testing.assert_allclose(L @ L.T, [[1.0, c], [c, 1.0]], rtol=1e-12)


def test_smooth_kernel_on_a_fine_grid_keeps_unit_variance():
    """Gaussian kernel on 601 points: m keeps variance 1 at each point.

    The matrix is numerically singular, Cholesky fails on it. Tolerance
    1e-8: negative rounding eigenvalues (~1e-16 × 601) set to zero.
    """
    L = sqrt_correlation(np.linspace(0.0, 60.0, 601), 5.0, "gaussien")

    np.testing.assert_allclose(np.sum(L**2, axis=1), 1.0, atol=1e-8)


@pytest.mark.parametrize(
    "distribution, lo, hi, expected",
    [
        ("normale", 5.0, 1.0, ["« x »", "5", "1"]),
        ("normale", 1.0, 1.0, ["« x »"]),
        ("normale", 0.0, np.inf, ["« x »", "inf"]),
        ("lognormale", 0.0, 1.0, ["« x »", "lognormale"]),
    ],
    ids=["inverted", "empty", "infinite", "lognormal not positive"],
)
def test_bad_band_refused(distribution, lo, hi, expected):
    with pytest.raises(ValueError) as e:
        Parameter("x", distribution, lo, hi)

    assert [f for f in expected if f not in str(e.value)] == []


def test_bad_band_on_a_curve_names_the_abscissa():
    """Curve whose band inverts at t = 20: the message gives the place."""
    t = np.array([0.0, 10.0, 20.0, 30.0])

    with pytest.raises(ValueError) as e:
        Parameter(
            "k",
            "normale",
            [1.0, 1.0, 3.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
            t,
            "gaussien",
            5.0,
        )

    assert "« k »" in str(e.value) and "20" in str(e.value)


def test_prior_writes_each_parameter_under_its_name():
    """Content of parametres.npz, in YAML order.

    Scalar (n,), curve (n, points) and its abscissa. Normal band
    [-Z95, Z95]: the physical value is m itself.
    """
    t = np.array([0.0, 1.0, 2.0])
    prior = Prior(
        [
            Parameter("a", "normale", -Z95, Z95),
            Parameter("k", "normale", -Z95, Z95, t, "gaussien", 1.0),
            Parameter("b", "normale", -Z95, Z95),
        ]
    )
    m = np.arange(10.0).reshape(2, 5)

    x = prior.to_physical(m)

    assert sorted(x) == ["a", "b", "k", "k.abscisse"]
    np.testing.assert_allclose(x["a"], m[:, 0], rtol=1e-12)
    np.testing.assert_allclose(x["k"], m[:, 1:4], rtol=1e-12)
    np.testing.assert_allclose(x["b"], m[:, 4], rtol=1e-12)
    np.testing.assert_array_equal(x["k.abscisse"], t)
