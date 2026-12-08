import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esmda.data import Observations, Series, load_series  # noqa: E402

GRID = np.linspace(0, 10, 1001)


def _write(tmp_path, name, rows):
    f = tmp_path / f"{name}.txt"
    np.savetxt(f, np.asarray(rows, dtype=float))
    return f


def _obs():
    a = Series("a", np.array([0.013, 2.5, 7.777]), np.array([300.0, 500.0, 400.0]), 2.0, 0.01)
    b = Series("b", np.array([1.0, 3.21]), np.array([310.0, 320.0]), 5.0, 0.0)   # finit plus tôt
    return Observations([a, b], GRID)


def test_stacking_d_obs_and_r_var():
    o = _obs()
    assert o.size == 5
    np.testing.assert_array_equal(o.d_obs, [300, 500, 400, 310, 320])
    np.testing.assert_array_equal(o.r_var, [4, 4, 4, 25, 25])
    assert o.slices == {"a": slice(0, 3), "b": slice(3, 5)}


def test_build_G_interpolates_simulation_at_measurement_times():
    o = _obs()
    rng = np.random.default_rng(0)
    slope, offset = rng.uniform(1, 5, (4, 1)), rng.uniform(250, 350, (4, 1))
    sims = {"a": offset + slope * GRID, "b": 2 * offset + slope * GRID}  # linéaire ⇒ interpolation exacte
    G = o.build_G(sims)
    assert G.shape == (4, 5)
    np.testing.assert_allclose(G[:, :3], offset + slope * o.series[0].times, rtol=1e-12)
    np.testing.assert_allclose(G[:, 3:], 2 * offset + slope * o.series[1].times, rtol=1e-12)


def test_build_G_on_grid_points_and_end_points():
    s = Series("a", np.array([0.0, 5.0, 10.0]), np.zeros(3), 1.0, 0.0)
    o = Observations([s], GRID)
    sim = np.sin(GRID)[None, :]
    np.testing.assert_allclose(o.build_G({"a": sim})[0], np.sin([0.0, 5.0, 10.0]), atol=1e-12)


@pytest.mark.parametrize("sims,message", [
    ({"a": np.zeros((4, 1001))}, "manquantes pour les séries : b"),
    ({"a": np.zeros((4, 1001)), "b": np.zeros((4, 1000))}, r"attendue \(nombre de membres, 1001\)"),
    ({"a": np.zeros((4, 1001)), "b": np.zeros((3, 1001))}, "3 membres"),
    ({"a": np.zeros((4, 1001)), "b": np.full((4, 1001), np.nan)}, "NaN"),
])
def test_build_G_errors(sims, message):
    with pytest.raises(ValueError, match=message):
        _obs().build_G(sims)


@pytest.mark.parametrize("rows,sigma,message", [
    ([[1, 300], [12, 310]], 2, "ne couvre que"),
    ([[-1, 300], [2, 310]], 2, "ne couvre que"),
    ([[1, 300], [1, 310]], 2, "strictement croissants"),
    ([[1, 300], [2, np.nan]], 2, "NaN"),
    ([[1, 300, 0], [2, 310, 0]], 2, "2 colonnes"),
    ([[1, 300], [2, 310]], 0, "sigma"),
])
def test_load_series_errors(tmp_path, rows, sigma, message):
    with pytest.raises(ValueError, match=message):
        load_series("s", _write(tmp_path, "s", rows), sigma, 0.0, GRID)


def test_duplicate_series_refused():
    s = Series("a", np.array([1.0]), np.array([300.0]), 1.0, 0.0)
    with pytest.raises(ValueError, match="double"):
        Observations([s, s], GRID)


def test_write_positions(tmp_path):
    f = tmp_path / "positions.txt"
    _obs().write_positions(f)
    np.testing.assert_array_equal(np.loadtxt(f), [0.01, 0.0])
    assert len(f.read_text().splitlines()) == 2


def test_build_G_from_tc_matches_dict_version():
    o = _obs()
    tc = np.random.default_rng(0).uniform(300, 900, (6, 2, 1001))
    np.testing.assert_array_equal(o.build_G_from_tc(tc), o.build_G({"a": tc[:, 0], "b": tc[:, 1]}))


@pytest.mark.parametrize("shape,n_members,message", [
    ((6, 2002), None, "3 dimensions attendues"),
    ((6, 3, 1001), None, "3 capteurs"),
    ((6, 2, 1000), None, "1000 instants"),
    ((6, 1001, 2), None, "1001 capteurs"),          # axes inversés : détecté
    ((6, 2, 1001), 5, "6 membres"),
])
def test_build_G_from_tc_errors(shape, n_members, message):
    with pytest.raises(ValueError, match=message):
        _obs().build_G_from_tc(np.zeros(shape), n_members)


def test_empty_measurement_file(tmp_path):
    f = tmp_path / "vide.txt"
    f.write_text("# temps  temperature\n")
    with pytest.raises(ValueError, match="aucune mesure"):
        load_series("s", f, 1.0, 0.0, GRID)
