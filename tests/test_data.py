import numpy as np
import pytest

from esmda.data import Observations, Series, load_series


def observations():
    a = Series("a", np.array([0.0, 2.5, 7.777, 10.0]), np.array([300.0, 500.0, 400.0, 350.0]), 2.0)
    b = Series("b", np.array([1.0, 3.21]), np.array([310.0, 320.0]), 5.0)      # finit plus tôt
    return Observations([a, b])


def linear_sorties(ne=4, seed=0):
    """Sorties linéaires (interpolation exacte), chaque série sur sa propre abscisse."""
    rng = np.random.default_rng(seed)
    slope, offset = rng.uniform(1, 5, (ne, 1)), rng.uniform(250, 350, (ne, 1))
    xa, xb = np.linspace(0, 10, 1001), np.linspace(0, 4, 17)
    return {"a": offset + slope * xa, "a.abscisse": xa, "b": 2 * offset + slope * xb, "b.abscisse": xb,
            "autre": np.zeros(3)}, slope, offset          # une entrée en trop est ignorée


def test_stacking():
    o = observations()
    np.testing.assert_array_equal(o.d_obs, [300, 500, 400, 350, 310, 320])
    np.testing.assert_array_equal(o.C_D, [4, 4, 4, 4, 25, 25])


def test_d_interpolates_each_series_on_its_own_abscissa():
    o = observations()
    sorties, slope, offset = linear_sorties()
    d = o.d_from_sorties(sorties, 4)
    np.testing.assert_allclose(d[:, :4], offset + slope * o.series[0].x, rtol=1e-12)
    np.testing.assert_allclose(d[:, 4:], 2 * offset + slope * o.series[1].x, rtol=1e-12)


def _drop(k):
    return lambda s: s.pop(k)


@pytest.mark.parametrize("change,message", [
    (_drop("b"), "« b » manquant"),
    (_drop("a.abscisse"), "« a.abscisse » manquant"),
    (lambda s: s.update(a=s["a"].T), r"série « a » : valeurs de forme \(1001, 4\)"),
    (lambda s: s.update(a=s["a"][:3]), r"attendu \(4, n\)"),
    (lambda s: s.update({"b.abscisse": s["b.abscisse"][::-1]}), "strictement croissante"),
    (lambda s: s.update({"b.abscisse": np.linspace(2, 4, 17)}), r"couvre \[2, 4\], les mesures vont de 1"),
    (lambda s: s["a"].__setitem__((2, 5), np.nan), r"NaN ou infinies pour les calculs \[2\]"),
])
def test_d_errors(change, message):
    sorties, _, _ = linear_sorties()
    change(sorties)
    with pytest.raises(ValueError, match=message):
        observations().d_from_sorties(sorties, 4)


def test_scalar_measurement_takes_one_value_per_run():
    o = Observations([Series("y", None, np.array([-1.2]), 1.0), Series("b", np.array([1.0, 3.0]),
                                                                       np.array([3.0, 5.0]), 1.0)])
    sorties = {"y": np.array([0.5, 1.5, 2.5]), "b": np.tile([1.0, 2.0, 3.0, 4.0], (3, 1)),
               "b.abscisse": np.array([0.0, 1.0, 2.0, 3.0])}
    np.testing.assert_array_equal(o.d_from_sorties(sorties, 3), [[0.5, 2, 4], [1.5, 2, 4], [2.5, 2, 4]])
    with pytest.raises(ValueError, match="pas d'abscisse attendue"):
        o.d_from_sorties({**sorties, "y.abscisse": np.array([0.0])}, 3)
    with pytest.raises(ValueError, match=r"attendu \(3,\) : une valeur par calcul"):
        o.d_from_sorties({**sorties, "y": np.zeros((3, 1))}, 3)


def test_misfit_in_sigma_units():
    o = observations()
    d = o.d_obs + np.r_[np.full(4, 2.0), np.full(2, 10.0)]          # 1 σ sur a, 2 σ sur b
    assert o.misfit(d[None]) == pytest.approx({"a": 1.0, "b": 2.0})


@pytest.mark.parametrize("rows,message", [
    ([[1, 300], [1, 310]], "strictement croissantes"),
    ([[1, 300], [2, np.nan]], "NaN"),
    ([[1, 300, 0.5], [2, 310, 0.5]], "écrivez « sigma: derniere_colonne »"),
    ([[1, 300, 0.5, 1], [2, 310, 0.5, 1]], "2 colonnes .* 4 trouvées"),
    ([], "aucune mesure"),
])
def test_load_series_errors(tmp_path, rows, message):
    f = tmp_path / "s.txt"
    np.savetxt(f, np.asarray(rows, dtype=float))
    with pytest.raises(ValueError, match=message):
        load_series("s", f, 2.0)


def test_sigma_in_last_column(tmp_path):
    f = tmp_path / "s.txt"
    np.savetxt(f, [[0, 3.0, 0.3], [2, 7.9, 0.7], [4, 16.1, 1.5]])
    s = load_series("s", f, None)
    np.testing.assert_array_equal(s.values, [3.0, 7.9, 16.1])
    o = Observations([s, Series("b", np.array([1.0]), np.array([5.0]), 2.0)])
    np.testing.assert_allclose(o.C_D, [0.09, 0.49, 2.25, 4.0])


@pytest.mark.parametrize("rows,message", [
    ([[1, 300], [2, 310]], "n'a que 2 colonnes"),
    ([[1, 300, 0.5], [2, 310, 0.0]], r"sigma doit être > 0 .*mesure n° 2, abscisse 2"),
    ([[1, 300, 0.5], [2, 310, np.nan]], "NaN"),
])
def test_sigma_in_last_column_errors(tmp_path, rows, message):
    f = tmp_path / "s.txt"
    np.savetxt(f, np.asarray(rows, dtype=float))
    with pytest.raises(ValueError, match=message):
        load_series("s", f, None)


def test_empty_computed_curve_is_refused():
    o = Observations([Series("s", np.array([1.0]), np.array([2.0]), 1.0)])
    with pytest.raises(ValueError, match="n ≥ 1"):
        o.d_from_sorties({"s": np.zeros((3, 0)), "s.abscisse": np.zeros(0)}, 3)
