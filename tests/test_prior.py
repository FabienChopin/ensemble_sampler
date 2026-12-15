"""Prior : lois (m gaussien -> valeur physique), noyaux de corrélation des courbes, bandes refusées.

Valeurs attendues tirées des définitions : 95 % d'une loi normale entre ±Z95 avec
Z95 = 1,959963984540054 (quantile 97,5 %) ; noyaux de Rasmussen & Williams (2006), § 4.2.
"""
import numpy as np
import pytest

from esmda.prior import Parameter, Prior, sqrt_correlation

Z95 = 1.959963984540054


@pytest.mark.parametrize("law, lo, hi, attendu", [
    ("normale", 2.0, 6.0, [2.0, 4.0, 6.0]),              # milieu, et les bords de la bande à ±Z95
    ("normale", -6.0, -2.0, [-6.0, -4.0, -2.0]),         # bande négative acceptée
    ("lognormale", 2.0, 50.0, [2.0, 10.0, 50.0]),        # milieu géométrique
    ("uniforme", 0.0, 10.0, [0.25, 5.0, 9.75]),          # Φ(±Z95) = 2,5 % et 97,5 %
    ("uniforme", -10.0, 0.0, [-9.75, -5.0, -0.25]),
], ids=["normal", "normal negative", "lognormal", "uniform", "uniform negative"])
def test_law_maps_m_to_the_band(law, lo, hi, attendu):
    p = Parameter("x", law, lo, hi)

    x = p.to_physical(np.array([[-Z95], [0.0], [Z95]]))

    np.testing.assert_allclose(x[:, 0], attendu, rtol=1e-12)    # arrondis de exp, ndtr


def test_lognormal_value_stays_positive_for_any_m():
    """Quelle que soit la mise à jour d'ES-MDA (m sans borne), une valeur lognormale reste > 0."""
    p = Parameter("x", "lognormale", 1.0, 10.0)

    x = p.to_physical(np.array([[-40.0]]))[0, 0]

    assert x > 0.0


@pytest.mark.parametrize("m", [-40.0, 40.0], ids=["far below", "far above"])
def test_uniform_value_stays_within_its_bounds_for_any_m(m):
    p = Parameter("x", "uniforme", 0.0, 10.0)

    x = p.to_physical(np.array([[m]]))[0, 0]

    assert 0.0 <= x <= 10.0


@pytest.mark.parametrize("kernel, c", [
    ("gaussien", 0.32465246735834974),                   # exp(-h²/2)
    ("exponentiel", 0.22313016014842982),                # exp(-h)
    ("matern32", 0.26775660686440933),                   # (1 + √3 h) exp(-√3 h)
    ("matern52", 0.2831632713397992),                    # (1 + √5 h + 5h²/3) exp(-√5 h)
], ids=["gaussian", "exponential", "matern32", "matern52"])
def test_kernel_correlation_at_one_and_a_half_correlation_lengths(kernel, c):
    """Deux points distants de 1,5 ℓ (ℓ = 4) : corrélation du noyau en h = 1,5."""
    L = sqrt_correlation(np.array([0.0, 6.0]), 4.0, kernel)

    np.testing.assert_allclose(L @ L.T, [[1.0, c], [c, 1.0]], rtol=1e-12)


def test_smooth_kernel_on_a_fine_grid_keeps_unit_variance():
    """Noyau gaussien sur 601 points (matrice numériquement singulière, où Cholesky échoue) :
    m reste de variance 1 en chaque point. Tolérance 1e-8 : valeurs propres négatives d'arrondi
    (~1e-16 × 601) mises à zéro."""
    L = sqrt_correlation(np.linspace(0.0, 60.0, 601), 5.0, "gaussien")

    np.testing.assert_allclose(np.sum(L**2, axis=1), 1.0, atol=1e-8)


@pytest.mark.parametrize("law, lo, hi, faits", [
    ("normale", 5.0, 1.0, ["« x »", "5", "1"]),
    ("normale", 1.0, 1.0, ["« x »"]),
    ("normale", 0.0, np.inf, ["« x »", "inf"]),
    ("lognormale", 0.0, 1.0, ["« x »", "lognormale"]),
], ids=["inverted", "empty", "infinite", "lognormal not positive"])
def test_bad_band_refused(law, lo, hi, faits):
    with pytest.raises(ValueError) as e:
        Parameter("x", law, lo, hi)

    assert [f for f in faits if f not in str(e.value)] == []


def test_bad_band_on_a_curve_names_the_abscissa():
    """Courbe dont la bande s'inverse en t = 20 : le message donne l'endroit."""
    t = np.array([0.0, 10.0, 20.0, 30.0])

    with pytest.raises(ValueError) as e:
        Parameter("k", "normale", [1.0, 1.0, 3.0, 1.0], [2.0, 2.0, 2.0, 2.0], t, "gaussien", 5.0)

    assert "« k »" in str(e.value) and "20" in str(e.value)


def test_prior_writes_each_parameter_under_its_name():
    """Contenu de parametres.npz : scalaire (n,), courbe (n, points) et son abscisse, dans
    l'ordre du YAML. Bande normale [-Z95, Z95] : la valeur physique est m lui-même."""
    t = np.array([0.0, 1.0, 2.0])
    prior = Prior([Parameter("a", "normale", -Z95, Z95),
                   Parameter("k", "normale", -Z95, Z95, t, "gaussien", 1.0),
                   Parameter("b", "normale", -Z95, Z95)])
    m = np.arange(10.0).reshape(2, 5)

    x = prior.to_physical(m)

    assert sorted(x) == ["a", "b", "k", "k.abscisse"]
    np.testing.assert_allclose(x["a"], m[:, 0], rtol=1e-12)
    np.testing.assert_allclose(x["k"], m[:, 1:4], rtol=1e-12)
    np.testing.assert_allclose(x["b"], m[:, 4], rtol=1e-12)
    np.testing.assert_array_equal(x["k.abscisse"], t)
