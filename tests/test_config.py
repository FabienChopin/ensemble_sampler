"""Reading the configuration files.

What is accepted, and each error refused with the place at fault (section,
name, value or file), without crashing. Each case starts from the valid
YAML BASE below and replaces a piece of its text.
"""

import numpy as np
import pytest

from esmda.config import ConfigError, load_calcul, load_config, load_prior

Z95 = 1.959963984540054

BASE = """\
abscisses:
  t: {debut: 0.0, fin: 10.0, points: 11}
parametres:
  a: {loi: normale, bande: {entre: [0.0, 1.0]}}
  k:
    abscisse: t
    loi: normale
    bande: {reference: ref.txt, pourcent: 10}
    noyau: gaussien
    longueur_correlation: 2.0
sorties:
  y: {mesures: y.txt, sigma: 1.0}
  z: {valeur: 3.0, sigma: 0.5}
esmda: {membres: 10, iterations: 2, graine: 1, dossier: resultats}
"""
REF = "0 1.0\n10 2.0\n"  # reference of k: 1 at t = 0, 2 at t = 10
MEASUREMENTS = "1 0.5\n2 0.7\n"


def write_files(tmp_path, yaml=BASE, ref=REF, measurements=MEASUREMENTS):
    """Write the YAML, the reference and the measurements; return the YAML."""
    (tmp_path / "ref.txt").write_text(ref, encoding="utf-8")
    (tmp_path / "y.txt").write_text(measurements, encoding="utf-8")
    (tmp_path / "config.yaml").write_text(yaml, encoding="utf-8")
    return tmp_path / "config.yaml"


def physical_values(cfg, m):
    """Return the physical values for ONE member m (list of Nm numbers)."""
    return cfg["prior"].to_physical(np.array([m], dtype=float))


# ---------------- what is accepted ----------------


def test_base_configuration_is_valid(tmp_path):
    """BASE is valid: each refused case below is so for its change alone."""
    load_config(write_files(tmp_path))


@pytest.mark.parametrize(
    "before, after",
    [
        ("graine: 1", "graine: 0"),
        ("membres: 10", "membres: 2"),
        ("points: 11", "points: 2"),
    ],
    ids=["seed 0", "2 members", "2 points"],
)
def test_smallest_allowed_values_accepted(tmp_path, before, after):
    load_config(write_files(tmp_path, BASE.replace(before, after)))


@pytest.mark.parametrize(
    "band, m, expected",
    [
        ("{moyenne: 5.0, ecart_type: 2.0}", 1.0, 7.0),  # μ + σ
        ("{entre: [1e6, 4e6]}", 0.0, 2.5e6),  # 1e6 read as a number
    ],
    ids=["mean and std", "exponent without dot"],
)
def test_scalar_band_forms(tmp_path, band, m, expected):
    yaml = BASE.replace("{entre: [0.0, 1.0]}", band)
    cfg = load_config(write_files(tmp_path, yaml))

    a = physical_values(cfg, [m] + [0.0] * 11)["a"][0]

    assert a == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "band, ref, low, high",
    [
        # 1.5 ± 10%
        ("{reference: ref.txt, pourcent: 10}", REF, 1.35, 1.65),
        # 1.5 ± 0.5
        ("{reference: ref.txt, ecart: 0.5}", REF, 1.0, 2.0),
        # comment line ignored
        ("{reference: ref.txt, ecart: 0.5}", "# t (s)  k\n" + REF, 1.0, 2.0),
    ],
    ids=["percent", "offset", "comment line in the file"],
)
def test_curve_band_around_the_interpolated_reference(
    tmp_path, band, ref, low, high
):
    """At t = 5 (6th point), the interpolated reference is 1.5.

    m = ±Z95 gives the edges.
    """
    yaml = BASE.replace("{reference: ref.txt, pourcent: 10}", band)
    cfg = load_config(write_files(tmp_path, yaml, ref=ref))

    k_low = physical_values(cfg, [0.0] + [-Z95] * 11)["k"][0, 5]
    k_high = physical_values(cfg, [0.0] + [Z95] * 11)["k"][0, 5]

    assert (k_low, k_high) == (
        pytest.approx(low, rel=1e-12),
        pytest.approx(high, rel=1e-12),
    )


def test_paths_are_relative_to_the_yaml_not_to_the_current_folder(
    tmp_path, monkeypatch
):
    path = write_files(tmp_path)
    monkeypatch.chdir(path.anchor)

    cfg = load_config(path)

    assert cfg["esmda"]["dossier"] == (tmp_path / "resultats").resolve()


@pytest.mark.parametrize(
    "folder",
    ["$ESMDA_TEST_SCRATCH/inv", "~/scratch/inv"],
    ids=["variable", "home"],
)
def test_work_folder_expands_variables_and_home(
    tmp_path, monkeypatch, folder
):
    monkeypatch.setenv("ESMDA_TEST_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("HOME", str(tmp_path))
    yaml = BASE.replace("dossier: resultats", f"dossier: {folder}")

    cfg = load_config(write_files(tmp_path, yaml))

    assert cfg["esmda"]["dossier"] == (tmp_path / "scratch" / "inv").resolve()


FIXED = """\
  rho: {valeur: 7800}
  cells: {valeur: [1.0, 2.0, 3.0]}
  column: {valeur: column.txt}
  h: {valeur: h.txt}
"""


def test_fixed_parameters_repeated_for_every_member_and_not_in_m(tmp_path):
    """« valeur »: number, list, 1-column file, 2-column file.

    Same shapes in parametres.npz as an inverted parameter, so the code
    cannot tell them apart; m keeps only a and k (1 + 11 values).
    """
    (tmp_path / "column.txt").write_text("4\n5\n", encoding="utf-8")
    (tmp_path / "h.txt").write_text("0 10\n30 10\n31 50\n", encoding="utf-8")
    yaml = BASE.replace("sorties:", FIXED + "sorties:")
    cfg = load_config(write_files(tmp_path, yaml))

    x = cfg["prior"].to_physical(np.zeros((3, 12)))

    assert cfg["prior"].size == 12
    assert [p.name for p in cfg["prior"].params] == ["a", "k"]
    np.testing.assert_array_equal(x["rho"], [7800.0] * 3)
    np.testing.assert_array_equal(x["cells"], [[1.0, 2.0, 3.0]] * 3)
    np.testing.assert_array_equal(x["column"], [[4.0, 5.0]] * 3)
    np.testing.assert_array_equal(x["h"], [[10.0, 10.0, 50.0]] * 3)
    np.testing.assert_array_equal(x["h.abscisse"], [0.0, 30.0, 31.0])
    assert "cells.abscisse" not in x and "column.abscisse" not in x


def test_fixed_value_file_is_part_of_the_fingerprint(tmp_path):
    """Changing the file of a fixed curve changes the results: no resume."""
    (tmp_path / "h.txt").write_text("0 10\n1 20\n", encoding="utf-8")
    yaml = BASE.replace("sorties:", "  h: {valeur: h.txt}\nsorties:")
    before = load_config(write_files(tmp_path, yaml))["fingerprint"]
    (tmp_path / "h.txt").write_text("0 10\n1 21\n", encoding="utf-8")

    assert load_config(tmp_path / "config.yaml")["fingerprint"] != before


@pytest.mark.parametrize(
    "fixed, h, expected",
    [
        ("{valeur: 3, loi: normale}", None, ["parametres > f", "« loi »"]),
        ("{valeur: []}", None, ["parametres > f > valeur", "vide"]),
        ("{valeur: [1, deux]}", None, ["parametres > f > valeur", "deux"]),
        ("{valeur: absent.txt}", None, ["parametres > f", "absent.txt"]),
        ("{valeur: h.txt}", "0 1 2\n1 2 3\n", ["h.txt", "3 trouvées"]),
        ("{valeur: h.txt}", "0 1\n0 2\n", ["h.txt", "croissantes"]),
        ("{valeur: h.txt}", "0 1\n1 nan\n", ["h.txt", "NaN"]),
    ],
    ids=[
        "valeur with loi",
        "empty list",
        "list with a word",
        "missing file",
        "3 columns",
        "abscissa not increasing",
        "NaN",
    ],
)
def test_bad_fixed_parameter_refused(tmp_path, fixed, h, expected):
    if h is not None:
        (tmp_path / "h.txt").write_text(h, encoding="utf-8")
    yaml = BASE.replace("sorties:", f"  f: {fixed}\nsorties:")
    with pytest.raises(ConfigError) as e:
        load_config(write_files(tmp_path, yaml))
    for word in expected:
        assert word in str(e.value)


def test_all_parameters_fixed_refused(tmp_path):
    yaml = BASE.replace(PARAMETERS, "parametres:\n  a: {valeur: 1.0}\n")
    with pytest.raises(ConfigError, match="au moins un à estimer"):
        load_config(write_files(tmp_path, yaml))


# ---------------- what is refused ----------------

PARAMETERS = BASE[BASE.index("parametres:") : BASE.index("sorties:")]
OUTPUTS = BASE[BASE.index("sorties:") : BASE.index("esmda:")]


@pytest.mark.parametrize(
    "before, after, expected",
    [
        ("loi: normale, bande", "lois: normale, bande", ["lois", "« loi »"]),
        ("graine: 1, ", "", ["graine"]),
        ("esmda:", "bidule: 1\nesmda:", ["bidule"]),
        (
            "loi: normale, bande",
            "loi: gauss, bande",
            ["parametres > a", "gauss"],
        ),
        ("noyau: gaussien", "noyau: rbf", ["parametres > k", "rbf"]),
        ("abscisse: t", "abscisse: temps", ["parametres > k", "temps"]),
        ("membres: 10", "membres: dix", ["membres", "dix"]),
        ("membres: 10", "membres: 10.5", ["membres", "10.5"]),
        ("membres: 10", "membres: 1", ["membres"]),
        ("iterations: 2", "iterations: 0", ["iterations", "0"]),
        ("graine: 1", "graine: -1", ["graine", "-1"]),
        ("fin: 10.0", "fin: 0.0", ["abscisses > t"]),
        ("points: 11", "points: 1", ["abscisses > t"]),
        ("points: 11", "points: 2.5", ["points", "2.5"]),
        (
            "longueur_correlation: 2.0",
            "longueur_correlation: 0",
            ["longueur_correlation"],
        ),
        (
            "{entre: [0.0, 1.0]}",
            "{moyenne: 0.5}",
            ["parametres > a", "ecart_type"],
        ),
        (
            "{entre: [0.0, 1.0]}",
            "{moyenne: 0.5, ecart_type: 0}",
            ["ecart_type"],
        ),
        ("entre: [0.0, 1.0]", "entre: [0.0]", ["parametres > a"]),
        ("entre: [0.0, 1.0]", "entre: [1.0, 0.0]", ["« a »"]),
        (
            "loi: normale, bande: {entre: [0.0, 1.0]}",
            "loi: uniforme, bande: {moyenne: 0.0, ecart_type: 1.0}",
            ["parametres > a", "uniforme"],
        ),
        (
            "{entre: [0.0, 1.0]}",
            "{reference: ref.txt, pourcent: 10}",
            ["parametres > a"],
        ),
        ("pourcent: 10", "pourcent: -10", ["pourcent", "-10"]),
        ("reference: ref.txt", "reference: absent.txt", ["absent.txt"]),
        (
            "reference: ref.txt",
            "reference: $ESMDA_TEST_INDEFINIE/ref.txt",
            ["ESMDA_TEST_INDEFINIE"],
        ),
        ("  a: {", "  a b: {", ["a b"]),
        ("  a: {", "  a.b: {", ["a.b"]),
        (
            "z: {valeur: 3.0",
            "z: {mesures: y.txt, valeur: 3.0",
            ["sorties > z"],
        ),
        (
            "y: {mesures: y.txt, sigma: 1.0}",
            "y: {sigma: 1.0}",
            ["sorties > y"],
        ),
        (
            "y: {mesures: y.txt, sigma: 1.0}",
            "y: {mesures: y.txt, sigma: grand}",
            ["sorties > y", "grand"],
        ),
        ("sigma: 0.5", "sigma: derniere_colonne", ["sorties > z"]),
        ("sigma: 1.0", "sigma: 0", ["sorties > y", "0"]),
        (
            "  a: {loi: normale, bande: {entre: [0.0, 1.0]}}",
            "  a: 3",
            ["parametres > a"],
        ),
        ("dossier: resultats", "dossier: ''", ["dossier"]),
        ("  t: {debut: 0.0, fin: 10.0, points: 11}", "  - 1", ["abscisses"]),
        (PARAMETERS, "parametres: {}\n", ["parametres"]),
        (OUTPUTS, "sorties: {}\n", ["sorties"]),
    ],
    ids=[
        "unknown key, with suggestion",
        "missing key",
        "unknown section",
        "unknown distribution",
        "unknown kernel",
        "unknown abscissa",
        "not a number",
        "not an integer",
        "fewer than 2 members",
        "no iteration",
        "negative seed",
        "abscissa end before start",
        "abscissa of 1 point",
        "abscissa points not an integer",
        "zero correlation length",
        "mean without std",
        "zero std",
        "band of 1 number",
        "inverted band",
        "mean and std for a non-normal distribution",
        "reference for a scalar",
        "negative percent",
        "missing reference file",
        "undefined environment variable",
        "name with a space",
        "name with a dot",
        "both mesures and valeur",
        "neither mesures nor valeur",
        "sigma not a number",
        "per-measurement sigma for a scalar",
        "zero sigma",
        "parameter not a mapping",
        "empty work folder",
        "abscissas not a mapping",
        "no parameter",
        "no series",
    ],
)
def test_invalid_yaml_refused_with_its_location(
    tmp_path, monkeypatch, before, after, expected
):
    monkeypatch.delenv("ESMDA_TEST_INDEFINIE", raising=False)
    path = write_files(tmp_path, BASE.replace(before, after))

    with pytest.raises(ConfigError) as e:
        load_config(path)

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in expected if f not in message] == []


@pytest.mark.parametrize(
    "content, expected",
    [
        ("", ["« y »", "y.txt"]),
        ("1 0.5 0.1\n2 0.7 0.1\n", ["« y »", "derniere_colonne"]),
        ("1 0.5 0.1 0.2 0.3 0.4 0.5\n", ["« y »", "7"]),
        ("1 0.5\n2 nan\n", ["« y »", "y.txt"]),
        ("2 0.5\n1 0.7\n", ["« y »", "y.txt"]),
        ("1 0.5\n1 0.7\n", ["« y »", "y.txt"]),
        ("1 0.5\n2 abc\n", ["« y »", "y.txt"]),
    ],
    ids=[
        "empty",
        "3 columns with a fixed sigma",
        "7 columns",
        "NaN",
        "abscissas not increasing",
        "abscissa repeated",
        "not numbers",
    ],
)
def test_bad_measurement_file_refused(tmp_path, content, expected):
    with pytest.raises(ConfigError) as e:
        load_config(write_files(tmp_path, measurements=content))

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in expected if f not in message] == []


@pytest.mark.parametrize(
    "content, expected",
    [
        ("1 0.5\n2 0.7\n", ["« y »", "y.txt"]),
        ("1 0.5 0.2\n7 0.7 -0.1\n", ["« y »", "7", "-0.1"]),
        ("1 0.5 0.2\n7 0.7 0\n", ["« y »", "7"]),
    ],
    ids=[
        "no sigma column",
        "negative sigma in the file",
        "zero sigma in the file",
    ],
)
def test_bad_per_measurement_sigma_refused(tmp_path, content, expected):
    yaml = BASE.replace(
        "y: {mesures: y.txt, sigma: 1.0}",
        "y: {mesures: y.txt, sigma: derniere_colonne}",
    )

    with pytest.raises(ConfigError) as e:
        load_config(write_files(tmp_path, yaml, measurements=content))

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in expected if f not in message] == []


@pytest.mark.parametrize(
    "content, expected",
    [
        ("", ["ref.txt"]),
        ("0 1.0\n10 nan\n", ["ref.txt"]),
        ("0 1.0 3 3 3 3 3\n10 2.0 3 3 3 3 3\n", ["ref.txt", "7"]),
        ("10 2.0\n0 1.0\n", ["ref.txt"]),
        ("0 1.0\n0 1.5\n10 2.0\n", ["ref.txt"]),
        ("0.5 1.0\n10 2.0\n", ["ref.txt", "0.5"]),
        ("0 1.0\n7 2.0\n", ["ref.txt", "7", "10"]),
        ("0 1.0\n10 abc\n", ["ref.txt"]),
    ],
    ids=[
        "empty",
        "NaN",
        "7 columns",
        "abscissas not increasing",
        "abscissa repeated",
        "starts after the abscissa",
        "does not cover the abscissa",
        "not numbers",
    ],
)
def test_bad_reference_file_refused(tmp_path, content, expected):
    with pytest.raises(ConfigError) as e:
        load_config(write_files(tmp_path, ref=content))

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in expected if f not in message] == []


@pytest.mark.parametrize(
    "content",
    [b"\xff\xfe pas de l'UTF-8", b"parametres: [", b"- une\n- liste\n", b""],
    ids=["not UTF-8", "YAML syntax error", "a list, not sections", "empty"],
)
def test_unreadable_yaml_refused_with_its_path(tmp_path, content):
    (tmp_path / "config.yaml").write_bytes(content)

    with pytest.raises(ConfigError) as e:
        load_config(tmp_path / "config.yaml")

    assert "config.yaml" in str(e.value)


def test_missing_yaml_refused_with_its_path(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(tmp_path / "absent.yaml")

    assert "absent.yaml" in str(e.value)


def test_calcul_accepts_a_single_command(tmp_path):
    (tmp_path / "calcul.yaml").write_text(
        "commandes: ./lancer.sh\n", encoding="utf-8"
    )

    calcul = load_calcul(tmp_path / "calcul.yaml")

    assert calcul["commandes"] == ["./lancer.sh"]


@pytest.mark.parametrize(
    "content",
    [
        "commandes: []\n",
        "commandes: ['']\n",
        "commandes: [1, 2]\n",
        "autre: x\n",
    ],
    ids=["empty list", "empty command", "not text", "no commandes key"],
)
def test_bad_calcul_refused(tmp_path, content):
    (tmp_path / "calcul.yaml").write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError) as e:
        load_calcul(tmp_path / "calcul.yaml")

    assert "commandes" in str(e.value)


def test_missing_calcul_refused_with_its_path(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_calcul(tmp_path / "calcul.yaml")

    assert "calcul.yaml" in str(e.value)


def test_prior_alone_requires_its_parametres_section(tmp_path):
    """load_prior (used to make data): without parametres, a clear error."""
    path = write_files(tmp_path, BASE[BASE.index("sorties:") :])

    with pytest.raises(ConfigError) as e:
        load_prior(path)

    assert "parametres" in str(e.value)
