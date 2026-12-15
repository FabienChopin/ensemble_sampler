"""Lecture des fichiers de configuration : ce qui est accepté, et chaque erreur refusée avec
l'endroit en cause (section, nom, valeur ou fichier), sans planter.

Chaque cas part du YAML valide BASE ci-dessous et y remplace un morceau de texte.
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
REF = "0 1.0\n10 2.0\n"          # référence de k : 1 en t = 0, 2 en t = 10
MESURES = "1 0.5\n2 0.7\n"


def ecrire(tmp_path, yaml=BASE, ref=REF, mesures=MESURES):
    (tmp_path / "ref.txt").write_text(ref, encoding="utf-8")
    (tmp_path / "y.txt").write_text(mesures, encoding="utf-8")
    (tmp_path / "config.yaml").write_text(yaml, encoding="utf-8")
    return tmp_path / "config.yaml"


def valeurs(cfg, m):
    """Valeurs physiques pour UN membre de paramètres m (liste de Nm nombres)."""
    return cfg["prior"].to_physical(np.array([m], dtype=float))


# ---------------- ce qui est accepté ----------------

def test_base_configuration_is_valid(tmp_path):
    """BASE est valide : chaque cas refusé plus bas l'est donc pour le seul morceau changé."""
    load_config(ecrire(tmp_path))


@pytest.mark.parametrize("avant, apres", [("graine: 1", "graine: 0"), ("membres: 10", "membres: 2"),
                                          ("points: 11", "points: 2")], ids=["seed 0", "2 members", "2 points"])
def test_smallest_allowed_values_accepted(tmp_path, avant, apres):
    load_config(ecrire(tmp_path, BASE.replace(avant, apres)))


@pytest.mark.parametrize("bande, m, attendu", [
    ("{moyenne: 5.0, ecart_type: 2.0}", 1.0, 7.0),                       # μ + σ
    ("{entre: [1e6, 4e6]}", 0.0, 2.5e6),                                 # 1e6 lu comme un nombre
], ids=["mean and std", "exponent without dot"])
def test_scalar_band_forms(tmp_path, bande, m, attendu):
    cfg = load_config(ecrire(tmp_path, BASE.replace("{entre: [0.0, 1.0]}", bande)))

    assert valeurs(cfg, [m] + [0.0] * 11)["a"][0] == pytest.approx(attendu, rel=1e-12)


@pytest.mark.parametrize("bande, ref, bas, haut", [
    ("{reference: ref.txt, pourcent: 10}", REF, 1.35, 1.65),             # 1,5 ± 10 %
    ("{reference: ref.txt, ecart: 0.5}", REF, 1.0, 2.0),                 # 1,5 ± 0,5
    ("{reference: ref.txt, ecart: 0.5}", "# t (s)  k\n" + REF, 1.0, 2.0),   # ligne de commentaire ignorée
], ids=["percent", "offset", "comment line in the file"])
def test_curve_band_around_the_interpolated_reference(tmp_path, bande, ref, bas, haut):
    """En t = 5 (6ᵉ point), la référence interpolée vaut 1,5 ; m = ±Z95 donne les bords."""
    cfg = load_config(ecrire(tmp_path, BASE.replace("{reference: ref.txt, pourcent: 10}", bande), ref=ref))

    k_bas = valeurs(cfg, [0.0] + [-Z95] * 11)["k"][0, 5]
    k_haut = valeurs(cfg, [0.0] + [Z95] * 11)["k"][0, 5]

    assert (k_bas, k_haut) == (pytest.approx(bas, rel=1e-12), pytest.approx(haut, rel=1e-12))


def test_paths_are_relative_to_the_yaml_not_to_the_current_folder(tmp_path, monkeypatch):
    path = ecrire(tmp_path)
    monkeypatch.chdir(path.anchor)

    cfg = load_config(path)

    assert cfg["esmda"]["dossier"] == (tmp_path / "resultats").resolve()


@pytest.mark.parametrize("dossier", ["$ESMDA_TEST_SCRATCH/inv", "~/scratch/inv"], ids=["variable", "home"])
def test_work_folder_expands_variables_and_home(tmp_path, monkeypatch, dossier):
    monkeypatch.setenv("ESMDA_TEST_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("HOME", str(tmp_path))

    cfg = load_config(ecrire(tmp_path, BASE.replace("dossier: resultats", f"dossier: {dossier}")))

    assert cfg["esmda"]["dossier"] == (tmp_path / "scratch" / "inv").resolve()


# ---------------- ce qui est refusé ----------------

PARAMETRES = BASE[BASE.index("parametres:"):BASE.index("sorties:")]
SORTIES = BASE[BASE.index("sorties:"):BASE.index("esmda:")]


@pytest.mark.parametrize("avant, apres, faits", [
    ("loi: normale, bande", "lois: normale, bande", ["lois", "« loi »"]),
    ("graine: 1, ", "", ["graine"]),
    ("esmda:", "bidule: 1\nesmda:", ["bidule"]),
    ("loi: normale, bande", "loi: gauss, bande", ["parametres > a", "gauss"]),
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
    ("longueur_correlation: 2.0", "longueur_correlation: 0", ["longueur_correlation"]),
    ("{entre: [0.0, 1.0]}", "{moyenne: 0.5}", ["parametres > a", "ecart_type"]),
    ("{entre: [0.0, 1.0]}", "{moyenne: 0.5, ecart_type: 0}", ["ecart_type"]),
    ("entre: [0.0, 1.0]", "entre: [0.0]", ["parametres > a"]),
    ("entre: [0.0, 1.0]", "entre: [1.0, 0.0]", ["« a »"]),
    ("loi: normale, bande: {entre: [0.0, 1.0]}", "loi: uniforme, bande: {moyenne: 0.0, ecart_type: 1.0}",
     ["parametres > a", "uniforme"]),
    ("{entre: [0.0, 1.0]}", "{reference: ref.txt, pourcent: 10}", ["parametres > a"]),
    ("pourcent: 10", "pourcent: -10", ["pourcent", "-10"]),
    ("reference: ref.txt", "reference: absent.txt", ["absent.txt"]),
    ("reference: ref.txt", "reference: $ESMDA_TEST_INDEFINIE/ref.txt", ["ESMDA_TEST_INDEFINIE"]),
    ("  a: {", "  a b: {", ["a b"]),
    ("  a: {", "  a.b: {", ["a.b"]),
    ("z: {valeur: 3.0", "z: {mesures: y.txt, valeur: 3.0", ["sorties > z"]),
    ("y: {mesures: y.txt, sigma: 1.0}", "y: {sigma: 1.0}", ["sorties > y"]),
    ("y: {mesures: y.txt, sigma: 1.0}", "y: {mesures: y.txt, sigma: grand}", ["sorties > y", "grand"]),
    ("sigma: 0.5", "sigma: derniere_colonne", ["sorties > z"]),
    ("sigma: 1.0", "sigma: 0", ["sorties > y", "0"]),
    ("  a: {loi: normale, bande: {entre: [0.0, 1.0]}}", "  a: 3", ["parametres > a"]),
    ("dossier: resultats", "dossier: ''", ["dossier"]),
    ("  t: {debut: 0.0, fin: 10.0, points: 11}", "  - 1", ["abscisses"]),
    (PARAMETRES, "parametres: {}\n", ["parametres"]),
    (SORTIES, "sorties: {}\n", ["sorties"]),
], ids=["unknown key, with suggestion", "missing key", "unknown section", "unknown law", "unknown kernel",
        "unknown abscissa", "not a number", "not an integer", "fewer than 2 members", "no iteration",
        "negative seed", "abscissa end before start", "abscissa of 1 point", "abscissa points not an integer",
        "zero correlation length", "mean without std", "zero std", "band of 1 number",
        "inverted band", "mean and std for a non-normal law", "reference for a scalar", "negative percent", "missing reference file",
        "undefined environment variable", "name with a space", "name with a dot", "both mesures and valeur",
        "neither mesures nor valeur", "sigma not a number", "per-measurement sigma for a scalar", "zero sigma",
        "parameter not a mapping", "empty work folder", "abscissas not a mapping", "no parameter", "no series"])
def test_invalid_yaml_refused_with_its_location(tmp_path, monkeypatch, avant, apres, faits):
    monkeypatch.delenv("ESMDA_TEST_INDEFINIE", raising=False)
    path = ecrire(tmp_path, BASE.replace(avant, apres))

    with pytest.raises(ConfigError) as e:
        load_config(path)

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in faits if f not in message] == []


@pytest.mark.parametrize("contenu, faits", [
    ("", ["« y »", "y.txt"]),
    ("1 0.5 0.1\n2 0.7 0.1\n", ["« y »", "derniere_colonne"]),
    ("1 0.5 0.1 0.2 0.3 0.4 0.5\n", ["« y »", "7"]),
    ("1 0.5\n2 nan\n", ["« y »", "y.txt"]),
    ("2 0.5\n1 0.7\n", ["« y »", "y.txt"]),
    ("1 0.5\n1 0.7\n", ["« y »", "y.txt"]),
    ("1 0.5\n2 abc\n", ["« y »", "y.txt"]),
], ids=["empty", "3 columns with a fixed sigma", "7 columns", "NaN", "abscissas not increasing",
                                       "abscissa repeated", "not numbers"])
def test_bad_measurement_file_refused(tmp_path, contenu, faits):
    with pytest.raises(ConfigError) as e:
        load_config(ecrire(tmp_path, mesures=contenu))

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in faits if f not in message] == []


@pytest.mark.parametrize("contenu, faits", [
    ("1 0.5\n2 0.7\n", ["« y »", "y.txt"]),
    ("1 0.5 0.2\n7 0.7 -0.1\n", ["« y »", "7", "-0.1"]),
    ("1 0.5 0.2\n7 0.7 0\n", ["« y »", "7"]),
], ids=["no sigma column", "negative sigma in the file", "zero sigma in the file"])
def test_bad_per_measurement_sigma_refused(tmp_path, contenu, faits):
    yaml = BASE.replace("y: {mesures: y.txt, sigma: 1.0}", "y: {mesures: y.txt, sigma: derniere_colonne}")

    with pytest.raises(ConfigError) as e:
        load_config(ecrire(tmp_path, yaml, mesures=contenu))

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in faits if f not in message] == []


@pytest.mark.parametrize("contenu, faits", [
    ("", ["ref.txt"]),
    ("0 1.0\n10 nan\n", ["ref.txt"]),
    ("0 1.0 3 3 3 3 3\n10 2.0 3 3 3 3 3\n", ["ref.txt", "7"]),
    ("10 2.0\n0 1.0\n", ["ref.txt"]),
    ("0 1.0\n0 1.5\n10 2.0\n", ["ref.txt"]),
    ("0.5 1.0\n10 2.0\n", ["ref.txt", "0.5"]),
    ("0 1.0\n7 2.0\n", ["ref.txt", "7", "10"]),
    ("0 1.0\n10 abc\n", ["ref.txt"]),
], ids=["empty", "NaN", "7 columns", "abscissas not increasing", "abscissa repeated",
                                       "starts after the abscissa", "does not cover the abscissa", "not numbers"])
def test_bad_reference_file_refused(tmp_path, contenu, faits):
    with pytest.raises(ConfigError) as e:
        load_config(ecrire(tmp_path, ref=contenu))

    message = str(e.value).replace(str(tmp_path), "")
    assert [f for f in faits if f not in message] == []


@pytest.mark.parametrize("contenu", [b"\xff\xfe pas de l'UTF-8", b"parametres: [", b"- une\n- liste\n", b""],
                         ids=["not UTF-8", "YAML syntax error", "a list, not sections", "empty"])
def test_unreadable_yaml_refused_with_its_path(tmp_path, contenu):
    (tmp_path / "config.yaml").write_bytes(contenu)

    with pytest.raises(ConfigError) as e:
        load_config(tmp_path / "config.yaml")

    assert "config.yaml" in str(e.value)


def test_missing_yaml_refused_with_its_path(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_config(tmp_path / "absent.yaml")

    assert "absent.yaml" in str(e.value)


def test_calcul_accepts_a_single_command(tmp_path):
    (tmp_path / "calcul.yaml").write_text("commandes: ./lancer.sh\n", encoding="utf-8")

    assert load_calcul(tmp_path / "calcul.yaml")["commandes"] == ["./lancer.sh"]


@pytest.mark.parametrize("contenu", ["commandes: []\n", "commandes: ['']\n", "commandes: [1, 2]\n", "autre: x\n"],
                         ids=["empty list", "empty command", "not text", "no commandes key"])
def test_bad_calcul_refused(tmp_path, contenu):
    (tmp_path / "calcul.yaml").write_text(contenu, encoding="utf-8")

    with pytest.raises(ConfigError) as e:
        load_calcul(tmp_path / "calcul.yaml")

    assert "commandes" in str(e.value)


def test_missing_calcul_refused_with_its_path(tmp_path):
    with pytest.raises(ConfigError) as e:
        load_calcul(tmp_path / "calcul.yaml")

    assert "calcul.yaml" in str(e.value)


def test_prior_alone_requires_its_parametres_section(tmp_path):
    """load_prior (utilisé pour fabriquer des données) : sans section parametres, erreur claire."""
    path = ecrire(tmp_path, BASE[BASE.index("sorties:"):])

    with pytest.raises(ConfigError) as e:
        load_prior(path)

    assert "parametres" in str(e.value)
