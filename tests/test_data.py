"""Mesures et données prédites : lecture des séries, d construit depuis sorties.npz, écart aux mesures."""
import numpy as np
import pytest

from esmda.data import Observations, Series, load_series


def deux_series():
    """Série « y » mesurée en x = 1 et 2,5 (sigma 2), puis mesure scalaire « s » (sigma 0,5)."""
    return Observations([Series("y", np.array([1.0, 2.5]), np.array([3.0, 6.0]), 2.0),
                         Series("s", None, np.array([7.0]), 0.5)])


def sorties_valides():
    """Deux calculs : y = 2x + 1 et y = -x, calculés en x = 0 ; 1,5 ; 2 ; 3 ; s = 7 et 8."""
    x = np.array([0.0, 1.5, 2.0, 3.0])
    return {"y": np.stack([2 * x + 1, -x]), "y.abscisse": x, "s": np.array([7.0, 8.0])}


def test_d_is_each_curve_at_the_measurement_abscissas_in_yaml_order():
    obs = deux_series()

    d = obs.d_from_sorties(sorties_valides(), ne=2)

    np.testing.assert_allclose(d, [[3.0, 6.0, 7.0], [-1.0, -2.5, 8.0]], rtol=1e-12)


def test_observed_values_stacked_in_yaml_order():
    np.testing.assert_array_equal(deux_series().d_obs, [3.0, 6.0, 7.0])


def test_noise_variance_is_sigma_squared_in_yaml_order():
    np.testing.assert_array_equal(deux_series().C_D, [4.0, 4.0, 0.25])


def test_extra_entries_in_the_outputs_are_ignored():
    """Le code peut écrire d'autres courbes dans sorties.npz : seules les séries mesurées comptent."""
    d = deux_series().d_from_sorties({**sorties_valides(), "autre": np.ones((2, 9))}, ne=2)

    np.testing.assert_allclose(d, [[3.0, 6.0, 7.0], [-1.0, -2.5, 8.0]], rtol=1e-12)


@pytest.mark.parametrize("retirer, remplacer, faits", [
    ("y", {}, ["« y »"]),
    ("y.abscisse", {}, ["« y.abscisse »"]),
    (None, {"y": np.zeros((3, 4))}, ["« y »", "(3, 4)", "(2, n)"]),
    (None, {"y.abscisse": np.array([0.0, 2.0, 1.0, 3.0])}, ["« y »"]),
    (None, {"y.abscisse": np.array([0.0, 1.5, 1.5, 3.0])}, ["« y »"]),
    (None, {"y.abscisse": np.array([1.5, 2.0, 2.5, 3.0])}, ["« y »", "1.5"]),
    (None, {"y.abscisse": np.array([0.0, 1.0, 1.5, 2.0])}, ["« y »", "2.5"]),
    (None, {"y": np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, np.nan, 3.0]])}, ["« y »", "[1]"]),
    ("s", {}, ["« s »"]),
    (None, {"s.abscisse": np.array([0.0])}, ["« s.abscisse »"]),
    (None, {"s": np.array([7.0, 8.0, 9.0])}, ["« s »", "(3,)", "(2,)"]),
    (None, {"s": np.array([np.inf, 8.0])}, ["« s »", "[0]"]),
], ids=["curve missing", "abscissa missing", "wrong shape", "abscissa not increasing", "abscissa repeated",
        "measurements start before the curve",
        "measurements end after the curve", "NaN for one member", "scalar missing",
        "scalar with an abscissa", "scalar wrong shape", "scalar infinite"])
def test_bad_outputs_refused_with_the_series_at_fault(retirer, remplacer, faits):
    sorties = {**sorties_valides(), **remplacer}
    sorties.pop(retirer, None)

    with pytest.raises(ValueError) as e:
        deux_series().d_from_sorties(sorties, ne=2)

    assert [f for f in faits if f not in str(e.value)] == []


def test_misfit_is_the_mean_over_members_of_the_rms_error_in_sigma_per_series():
    """Série y : membre 1 à 1 sigma partout, membre 2 à 3 sigma -> (1 + 3) / 2 = 2.
    Série s : membre 1 à 4 sigma, membre 2 juste -> 2."""
    obs = Observations([Series("y", np.array([1.0, 2.0]), np.array([10.0, 20.0]), 2.0),
                        Series("s", None, np.array([5.0]), 0.5)])
    d = np.array([[12.0, 18.0, 7.0], [16.0, 26.0, 5.0]])

    assert obs.misfit(d) == {"y": pytest.approx(2.0, rel=1e-12), "s": pytest.approx(2.0, rel=1e-12)}


def test_sigma_of_each_measurement_read_from_the_last_column(tmp_path):
    f = tmp_path / "y.txt"
    f.write_text("1.0 10.0 0.5\n2.0 20.0 1.5\n", encoding="utf-8")

    s = load_series("y", f, sigma=None)

    np.testing.assert_array_equal(s.x, [1.0, 2.0])
    np.testing.assert_array_equal(s.values, [10.0, 20.0])
    np.testing.assert_array_equal(s.sigma, [0.5, 1.5])


def test_comment_lines_in_a_measurement_file_are_ignored(tmp_path):
    f = tmp_path / "y.txt"
    f.write_text("# temps (s)  temperature (K)\n1.0 10.0\n2.0 20.0\n", encoding="utf-8")

    s = load_series("y", f, sigma=1.0)

    np.testing.assert_array_equal(s.values, [10.0, 20.0])
