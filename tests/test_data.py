import numpy as np
import pytest

from esmda.data import Observations, Series, load_series

GRID = np.linspace(0, 10, 1001)


def observations():
    a = Series("a", np.array([0.0, 2.5, 7.777, 10.0]), np.array([300.0, 500.0, 400.0, 350.0]), 2.0, 0.01)
    b = Series("b", np.array([1.0, 3.21]), np.array([310.0, 320.0]), 5.0, 0.0)   # finit plus tôt
    return Observations([a, b], GRID)


def test_stacking():
    o = observations()
    np.testing.assert_array_equal(o.d_obs, [300, 500, 400, 350, 310, 320])
    np.testing.assert_array_equal(o.r_var, [4, 4, 4, 4, 25, 25])


def test_G_interpolates_simulation_at_measurement_times():
    o = observations()
    rng = np.random.default_rng(0)
    slope, offset = rng.uniform(1, 5, (4, 1)), rng.uniform(250, 350, (4, 1))
    sorties = np.stack([offset + slope * GRID, 2 * offset + slope * GRID], axis=1)    # linéaire : interpolation exacte
    G = o.G_from_sorties(sorties, 4)
    np.testing.assert_allclose(G[:, :4], offset + slope * o.series[0].times, rtol=1e-12)
    np.testing.assert_allclose(G[:, 4:], 2 * offset + slope * o.series[1].times, rtol=1e-12)


@pytest.mark.parametrize("sorties,message", [
    (np.zeros((4, 1001, 2)), r"forme \(4, 1001, 2\), attendue \(4, 2, 1001\)"),     # axes inversés
    (np.zeros((3, 2, 1001)), "attendue"),
    (np.full((4, 2, 1001), np.nan), "NaN"),
])
def test_G_errors(sorties, message):
    with pytest.raises(ValueError, match=message):
        observations().G_from_sorties(sorties, 4)


def test_misfit_in_sigma_units():
    o = observations()
    G = o.d_obs + np.r_[np.full(4, 2.0), np.full(2, 10.0)]          # 1 σ sur a, 2 σ sur b
    assert o.misfit(G[None]) == pytest.approx({"a": 1.0, "b": 2.0})


@pytest.mark.parametrize("rows,message", [
    ([[1, 300], [12, 310]], "ne couvre que"),
    ([[1, 300], [1, 310]], "strictement croissants"),
    ([[1, 300], [2, np.nan]], "NaN"),
    ([[1, 300, 0], [2, 310, 0]], "2 colonnes"),
    ([], "aucune mesure"),
])
def test_load_series_errors(tmp_path, rows, message):
    f = tmp_path / "s.txt"
    np.savetxt(f, np.asarray(rows, dtype=float))
    with pytest.raises(ValueError, match=message):
        load_series("s", f, 2.0, 0.0, GRID)
