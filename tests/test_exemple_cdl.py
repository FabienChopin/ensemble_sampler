"""The CDL example: adapter, fake code conduction1d, collector, full run.

preparer_membre.py writes membre.cdl (from default.cdl) and
source_term.txt for one member; conduction1d reads them and writes the
field; collecter.py interpolates it at the sensors.
"""

import importlib.machinery
import importlib.util
import re

import numpy as np
import pytest
from conftest import ROOT, copy_example

from esmda.cli import main

HERE = ROOT / "exemple_cdl"
T = np.linspace(0.0, 60.0, 7)  # abscissa of the source curves
K_T = np.array([300.0, 550.0, 800.0])  # abscissa of a 3-point conductivity


def load(path, name):
    """Import a script of the example as a module."""
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader(name, loader)
    )
    loader.exec_module(module)
    return module


ADAPTER = load(HERE / "adaptateur" / "preparer_membre.py", "preparer_cdl")
CODE = load(HERE / "code_jouet" / "conduction1d", "conduction1d")
COLLECTOR = load(HERE / "adaptateur" / "collecter.py", "collecter_cdl")


def flux(values=5e4, t=T):
    """Return the parametres.npz entries of a wall flux, 2 members."""
    v = np.broadcast_to(np.asarray(values, float), t.shape)
    return {"wall_flux": np.stack([v, 2 * v]), "wall_flux.abscisse": t}


def prepare(tmp_path, p, member=1):
    """Run preparer_membre.py for one member.

    Returns:
        (text of membre.cdl, rows of source_term.txt as lists of floats).
    """
    np.savez(tmp_path / "parametres.npz", **p)
    ADAPTER.main([tmp_path / "parametres.npz", member, tmp_path])
    cdl = (tmp_path / "membre.cdl").read_text(encoding="utf-8")
    source = (tmp_path / "source_term.txt").read_text(encoding="utf-8")
    return cdl, [
        [float(v) for v in line.split(",")] for line in source.splitlines()
    ]


def cdl_values(cdl, name):
    """Return the values of a variable, from the data: section."""
    data = cdl.split("\ndata:")[1]
    text = re.search(rf"^ {name} = ([^;]*);", data, re.M).group(1)
    return np.array(text.split(","), float)


def cdl_size(cdl, dim):
    """Return the size of a dimension of a CDL."""
    return ADAPTER.read_size(cdl.split("\ndata:")[0], dim)


# ---------------- preparer_membre.py: CDL ----------------


def test_curve_scalar_and_untouched_variables(tmp_path):
    """Curve of 3 points on a base of 5: dimension, abscissa and values.

    The scalar takes the value of the member; the rest is copied.
    """
    p = {
        "conductivity": np.array([[1.0, 1.1, 1.2], [2.0, 2.1, 2.2]]),
        "conductivity.abscisse": K_T,
        "density": np.array([1000.0, 3000.0]),
        **flux(),
    }

    cdl, _ = prepare(tmp_path, p, member=1)

    assert cdl_size(cdl, "n_conductivity") == 3
    np.testing.assert_array_equal(
        cdl_values(cdl, "conductivity_temperature"), K_T
    )
    np.testing.assert_array_equal(
        cdl_values(cdl, "conductivity"), [2.0, 2.1, 2.2]
    )
    np.testing.assert_array_equal(cdl_values(cdl, "density"), [3000.0])
    assert " heat_capacity = 1000 ;" in cdl
    assert 'conductivity:units = "W/m/K" ;' in cdl


@pytest.mark.parametrize(
    "p, expected",
    [
        ({"conductivity": np.ones(2)}, "scalaire dans config.yaml"),
        (
            {"density": np.ones((2, 3)), "density.abscisse": K_T},
            "scalaire dans le CDL",
        ),
        ({"density": np.ones((2, 3))}, "scalaire dans le CDL"),
        ({"densty": np.ones(2)}, "ni une variable du CDL"),
        ({"conductivity": np.ones((2, 3))}, "porte aussi"),
    ],
    ids=[
        "scalar into an array",
        "curve into a scalar",
        "array into a scalar",
        "typo",
        "array resizing a shared dimension",
    ],
)
def test_mismatch_with_the_cdl_stops(tmp_path, p, expected):
    with pytest.raises(SystemExit, match=expected):
        prepare(tmp_path, {**p, **flux()})


def test_array_without_abscissa_of_the_same_size_is_accepted(tmp_path):
    """5 values on n_conductivity (5 in the base): the abscissa is kept."""
    p = {"conductivity": np.array([[1.0] * 5, [2.0] * 5]), **flux()}

    cdl, _ = prepare(tmp_path, p)

    np.testing.assert_array_equal(cdl_values(cdl, "conductivity"), [2.0] * 5)
    np.testing.assert_array_equal(
        cdl_values(cdl, "conductivity_temperature"),
        [300, 425, 550, 675, 800],
    )


# ---------------- preparer_membre.py: source_term.txt ----------------


def test_flux_alone_other_columns_zero_and_times_in_time_table(tmp_path):
    cdl, rows = prepare(tmp_path, flux(np.arange(7.0)), member=1)

    assert rows[0] == list(T)
    assert rows[1:] == [[0.0, 2 * v, 0.0] for v in range(7)]
    assert cdl_size(cdl, "n_time") == 7
    np.testing.assert_array_equal(cdl_values(cdl, "time_table"), T)


def test_temperature_alone(tmp_path):
    p = {"wall_temperature": np.full((2, 7), 900.0)}
    p["wall_temperature.abscisse"] = T

    _, rows = prepare(tmp_path, p)

    assert rows[1:] == [[900.0, 0.0, 0.0]] * 7


def test_flux_and_h_on_the_same_times(tmp_path):
    """Times equal up to rounding (1e-12) are the same times."""
    p = {
        **flux(np.linspace(0.0, 6e4, 7)),
        "h": np.array([[10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0]] * 2),
        "h.abscisse": T * (1 + 1e-12),
    }

    cdl, rows = prepare(tmp_path, p, member=0)

    assert rows[0] == list(T)
    T_wall, q, h = np.array(rows[1:]).T
    assert not T_wall.any()
    np.testing.assert_array_equal(q, np.linspace(0.0, 6e4, 7))
    np.testing.assert_array_equal(h, [10, 10, 10, 10, 100, 100, 100])
    np.testing.assert_array_equal(cdl_values(cdl, "time_table"), T)


TEMPERATURE = {
    "wall_temperature": np.ones((2, 7)),
    "wall_temperature.abscisse": T,
}
H = {"h": np.ones((2, 7)), "h.abscisse": T}


@pytest.mark.parametrize(
    "p",
    [{**TEMPERATURE, **flux()}, H, {**TEMPERATURE, **H}, {}],
    ids=["temperature + flux", "h alone", "temperature + h", "none"],
)
def test_source_case_not_allowed_stops(tmp_path, p):
    with pytest.raises(SystemExit, match="cas possibles"):
        prepare(tmp_path, p)


def test_source_column_that_is_not_a_curve_stops(tmp_path):
    with pytest.raises(SystemExit, match="courbe du temps"):
        prepare(tmp_path, {"wall_flux": np.ones(2)})


@pytest.mark.parametrize(
    "h_t",
    [np.array([0.0, 30.0, 30.01, 60.0]), T + 1e-6],
    ids=["other times", "shifted times"],
)
def test_source_columns_on_different_times_stop(tmp_path, h_t):
    """Nothing is interpolated: different times stop the script."""
    p = {**flux(), "h": np.ones((2, h_t.size)), "h.abscisse": h_t}

    with pytest.raises(SystemExit, match="« h » : .* mêmes temps"):
        prepare(tmp_path, p)


# ---------------- conduction1d ----------------


def run_code(tmp_path, monkeypatch, p):
    """Prepare member 0 and run conduction1d in tmp_path.

    Returns:
        (exit code, CDL values, positions, times, field).
    """
    prepare(tmp_path, p, member=0)
    monkeypatch.chdir(tmp_path)
    code = CODE.main(["membre.cdl", "source_term.txt"])
    if code:
        return code, None, None, None, None
    x, t, field = COLLECTOR.read_field(tmp_path / "champ.csv")
    return code, CODE.read_cdl("membre.cdl"), x, t, field


def test_imposed_temperature_is_the_surface_temperature(
    tmp_path, monkeypatch
):
    p = {"wall_temperature": np.array([np.linspace(300.0, 900.0, 7)] * 2)}
    p["wall_temperature.abscisse"] = T

    code, _, x, t, field = run_code(tmp_path, monkeypatch, p)

    assert code == 0
    np.testing.assert_array_equal(x, np.linspace(0.0, 0.02, 41))
    np.testing.assert_array_equal(t, np.arange(61.0))
    np.testing.assert_allclose(field[:, 0], 300.0 + 10.0 * t)
    assert (field[:, -1] < field[:, 0] + 1e-9).all()  # heated from the front


def test_imposed_flux_energy_balance(tmp_path, monkeypatch):
    """Without losses, the heat in the wall is the flux times the time."""
    code, cdl, x, t, field = run_code(tmp_path, monkeypatch, flux(5e4))

    assert code == 0
    dx, rho_c = x[1] - x[0], 2000.0 * 1000.0
    weights = np.r_[0.5, np.ones(x.size - 2), 0.5] * dx
    energy = rho_c * (field - 300.0) @ weights
    np.testing.assert_allclose(energy, 5e4 * t, rtol=1e-9)


def test_losses_lower_the_temperature(tmp_path, monkeypatch):
    p = flux(5e4)
    _, _, _, _, without = run_code(tmp_path, monkeypatch, p)
    p.update({"h": np.full((2, 7), 100.0), "h.abscisse": T})
    _, _, _, _, with_h = run_code(tmp_path, monkeypatch, p)

    assert (with_h[1:, 0] < without[1:, 0]).all()


@pytest.mark.parametrize(
    "source, expected",
    [
        ("0,60\n900,1,0\n900,1,0\n", "l'un ou l'autre"),
        ("0,30\n0,1,0\n0,1,0\n", "time_table"),
        ("0,60\n0,1,0\n", "2 lignes de 3 colonnes"),
    ],
    ids=["temperature and flux", "times not those of the CDL", "row missing"],
)
def test_bad_source_term_exit_code_2(
    tmp_path, monkeypatch, capsys, source, expected
):
    prepare(tmp_path, flux(1.0, np.array([0.0, 60.0])), member=0)
    (tmp_path / "source_term.txt").write_text(source, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert CODE.main(["membre.cdl", "source_term.txt"]) == 2
    assert expected in capsys.readouterr().out


# ---------------- collecter.py ----------------


def test_sensors_interpolate_the_field(tmp_path):
    """Linear field T = 300 + 1e4 x: exact at any position."""
    x = np.linspace(0.0, 0.02, 5)
    rows = [np.r_[t, 300.0 + 1e4 * x + t] for t in (0.0, 1.0)]
    (tmp_path / "champ.csv").write_text(
        ",".join(map(str, x))
        + "\n"
        + "".join(",".join(map(str, r)) + "\n" for r in rows),
        encoding="utf-8",
    )

    sensors, t = COLLECTOR.read_sensors(tmp_path / "champ.csv")

    np.testing.assert_array_equal(t, [0.0, 1.0])
    for name, position in COLLECTOR.SONDES.items():
        np.testing.assert_allclose(sensors[name], 300.0 + 1e4 * position + t)


def test_sensor_outside_the_mesh_stops(tmp_path, monkeypatch):
    (tmp_path / "champ.csv").write_text("0,0.001\n0,300,300\n")
    monkeypatch.setitem(COLLECTOR.SONDES, "loin", 0.5)

    with pytest.raises(SystemExit, match="hors du maillage"):
        COLLECTOR.read_sensors(tmp_path / "champ.csv")


# ---------------- the whole example ----------------


def estimate_density(raw):
    """Make density inverted instead of fixed, in the YAML dict."""
    raw["parametres"]["density"] = {
        "loi": "normale",
        "bande": {"entre": [1800, 2200]},
    }


@pytest.mark.parametrize(
    "edit", [None, estimate_density], ids=["example", "density estimated"]
)
def test_example_runs_and_fixed_or_estimated_needs_no_adapter_change(
    tmp_path, edit
):
    """The real calcul.yaml, 4 members, 1 iteration.

    Fixed density: the same in every membre.cdl. Estimated: one per member,
    with no change but the YAML.
    """
    path = copy_example(tmp_path, 4, 1, edit=edit, name="exemple_cdl")
    assert main(["run", str(path)]) == 0

    last = path.parent / "resultats" / "iteration_1"
    density = [
        CODE.read_cdl(m / "membre.cdl")["density"][0]
        for m in sorted((last / "membres").iterdir())
    ]
    if edit is None:
        assert density == [2000.0] * 4
    else:
        assert len(set(density)) == 4
    with np.load(last / "sorties.npz") as s:
        assert set(s) >= set(COLLECTOR.SONDES)


def test_data_generator_writes_every_series_and_the_truth(tmp_path):
    path = copy_example(tmp_path, 4, 1, name="exemple_cdl")
    gen = load(path.parent / "generer_donnees.py", "generer_cdl")

    gen.generate(path, seed=1)

    for name in COLLECTOR.SONDES:
        data = np.loadtxt(path.parent / "mesures" / f"{name}.txt")
        assert data.shape == (30, 2)
    with np.load(path.parent / "mesures" / "parametres_vrais.npz") as f:
        assert set(f) == {"wall_flux", "conductivity"}
