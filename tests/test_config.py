import numpy as np
import pytest
from conftest import ROOT, make_example

from esmda.config import ConfigError, load_calcul, load_config
from esmda.prior import LAWS


def test_example_config():
    c = load_config(ROOT / "exemple" / "config.yaml")
    assert [s.name for s in c["sorties"].series] == ["temperature_de_surface", "thermocouple_1",
                                                     "thermocouple_2", "thermocouple_arriere"]
    assert list(c["prior"].slices) == ["temperature_surface", "conductivite"] and c["prior"].size == 626
    assert [p.law for p in c["prior"].params] == ["lognormale", "lognormale"]
    assert c["esmda"] == {"membres": 1000, "iterations": 4, "graine": 12345,
                          "dossier": ROOT / "exemple" / "resultats"}
    assert load_calcul(ROOT / "exemple" / "calcul.yaml")["commandes"][-1] == \
        'python3 adaptateur/concatener.py "$DOSSIER" "$MEMBRES"'
    with np.load(ROOT / "exemple" / "mesures" / "parametres_vrais.npz") as f:    # vérité fournie = ces paramètres
        assert {p.name: p.size for p in c["prior"].params} == {k: f[k].size for k in f}


def test_scalar_parameter_and_optional_abscissas(tmp_path):
    def edit(r):
        r.pop("abscisses")
        r["parametres"] = {"h": {"loi": "uniforme", "bande": {"entre": [10, 200]}}}
    p = load_config(make_example(tmp_path, edit))["prior"].params[0]
    assert (p.name, p.law, p.size, p.abscissa) == ("h", "uniforme", 1, None)


def test_normal_band_from_mean_and_standard_deviation(tmp_path):
    def edit(r):
        r["parametres"]["h"] = {"loi": "normale", "bande": {"moyenne": 1.0, "ecart_type": 0.5}}
    h = load_config(make_example(tmp_path, edit))["prior"].params[-1]
    m = np.array([-1.0, 0.0, 2.0])                                 # x = μ + σ m, exactement
    np.testing.assert_allclose(LAWS["normale"](h.lo, h.hi, m), 1.0 + 0.5 * m, rtol=0, atol=1e-15)


def test_scalar_measurement(tmp_path):
    def edit(r):
        r["sorties"]["flux"] = {"valeur": -1.2, "sigma": 0.5}
    o = load_config(make_example(tmp_path, edit))["sorties"]
    s = o.series[-1]
    assert (s.name, s.x, s.values.tolist(), s.sigma.tolist()) == ("flux", None, [-1.2], [0.5])
    assert o.d_obs[-1] == -1.2 and o.C_D[-1] == 0.25


P = lambda r: r["parametres"]["conductivite"]                         # noqa: E731


@pytest.mark.parametrize("edit,message", [
    (lambda r: P(r).update(noyau="cubique"), "noyau : « cubique » inconnu"),
    (lambda r: P(r).update(loi="tronquee"), "loi : « tronquee » inconnue. Choix possibles : normale"),
    (lambda r: P(r).pop("longueur_correlation"), "« longueur_correlation » est obligatoire"),
    (lambda r: P(r).update(longeur_correlation=3), "Vouliez-vous dire « longueur_correlation »"),
    (lambda r: P(r).update(abscisse="espace"), "abscisse : « espace » inconnue"),
    (lambda r: P(r)["bande"].update(ecart=100), "strictement positif"),
    (lambda r: P(r)["bande"].update(reference="absent.txt"), "introuvable"),
    (lambda r: P(r).update(bande={"entre": [3]}), r"deux nombres \[bas, haut\]"),
    (lambda r: r["parametres"].update(h={"loi": "normale", "noyau": "gaussien", "bande": {"entre": [1, 2]}}),
     "clé « noyau » inconnue"),
    (lambda r: r["parametres"].update(h={"loi": "normale", "bande": {"reference": "x.txt", "ecart": 1}}),
     "pour un scalaire"),
    (lambda r: r["parametres"].update({"ma conductivite": P(r)}), "sans espace"),
    (lambda r: P(r).update(bande={"moyenne": 1, "ecart_type": 0.2}), "n'est accepté que pour la loi normale"),
    (lambda r: r["parametres"].update(h={"loi": "uniforme", "bande": {"moyenne": 1, "ecart_type": 1}}),
     "n'est accepté que pour la loi normale"),
    (lambda r: r["parametres"].update(h={"loi": "normale", "bande": {"moyenne": 1}}), "« ecart_type » est obligatoire"),
    (lambda r: r["parametres"].update(h={"loi": "normale", "bande": {"moyenne": 1, "ecart_type": 0}}),
     "strictement positif"),
    (lambda r: P(r).update(loi=["lognormale"]), r"loi : « \['lognormale'\] » inconnue"),
    (lambda r: P(r).update(noyau={"a": 1}), "noyau : « {'a': 1} » inconnu"),
    (lambda r: r["parametres"].update({"a.abscisse": {"loi": "normale", "bande": {"entre": [0, 1]}}}),
     "un nom sans espace ni point"),
    (lambda r: r["sorties"].update({"t c": r["sorties"]["thermocouple_1"]}), "sorties > t c : un nom sans espace"),
    (lambda r: r["sorties"]["thermocouple_1"].update(valeur=3.0), "soit « mesures »"),
    (lambda r: r["sorties"].update(flux={"sigma": 1.0}), "soit « mesures »"),
    (lambda r: r["abscisses"]["temperature"].update(fin=3000), "couvrir toute l'abscisse"),
    (lambda r: r["abscisses"]["temps"].update(points=10.5), "entier"),
    (lambda r: r["sorties"]["thermocouple_1"].update(sigma=-1), "strictement positif"),
    (lambda r: r["sorties"]["thermocouple_1"].update(sigma="premiere_colonne"),
     "« premiere_colonne » non reconnu. Valeurs acceptées : un nombre"),
    (lambda r: r["sorties"]["thermocouple_1"].update(sigma="derniere_colonne"), "n'a que 2 colonnes"),
    (lambda r: r["sorties"].update(flux={"valeur": 1.0, "sigma": "derniere_colonne"}),
     "un nombre est attendu pour une mesure scalaire"),
    (lambda r: r["sorties"]["thermocouple_1"].update(position=0.0), "clé « position » inconnue"),
    (lambda r: r["esmda"].update(membres=1), "au moins 2 membres"),
    (lambda r: r["esmda"].update(simulation="x"), "clé « simulation » inconnue"),
    (lambda r: r["esmda"].update(dossier="$ESMDA_VARIABLE_ABSENTE/inv"), "ESMDA_VARIABLE_ABSENTE n'est pas définie"),
    (lambda r: r.pop("esmda"), "« esmda » est obligatoire"),
    (lambda r: r.update(donnees=1), "clé « donnees » inconnue"),
])
def test_config_errors_are_explicit(tmp_path, edit, message):
    with pytest.raises(ConfigError, match=message):
        load_config(make_example(tmp_path, edit))


def test_environment_variable_in_work_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ESMDA_TEST_SCRATCH", str(tmp_path / "scratch"))
    path = make_example(tmp_path, dossier="$ESMDA_TEST_SCRATCH/inv")
    assert load_config(path)["esmda"]["dossier"] == (tmp_path / "scratch" / "inv").resolve()


@pytest.mark.parametrize("content,message", [("commandes: []\n", "liste de commandes"),
                                             ("commande: ls\n", "Vouliez-vous dire « commandes »")])
def test_calcul_errors(tmp_path, content, message):
    (tmp_path / "calcul.yaml").write_text(content)
    with pytest.raises(ConfigError, match=message):
        load_calcul(tmp_path / "calcul.yaml")


def test_yaml_must_be_utf8(tmp_path):
    path = make_example(tmp_path)
    path.write_bytes(("# réglages\n" + path.read_text(encoding="utf-8")).encode("latin-1", "replace"))
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(path)


def test_yaml_reads_1e6_as_a_number(tmp_path):
    """YAML 1.1 lit 1.0e6 comme du texte : esmda l'accepte comme un nombre (exemple du README)."""
    path = make_example(tmp_path)
    text = path.read_text(encoding="utf-8").replace("sorties:", "  h:\n    loi: uniforme\n"
                                                    "    bande: {entre: [1.0e6, 4e6]}\nsorties:", 1)
    path.write_text(text, encoding="utf-8")
    h = load_config(path)["prior"].params[-1]
    assert (h.name, h.lo[0], h.hi[0]) == ("h", 1e6, 4e6)


@pytest.mark.parametrize("content,message", [("300 1.0\n800 nan\n1500 2.0\n", "NaN"),
                                             ("300 a\n1500 2\n", "impossible de le lire"),
                                             ("# vide\n", "aucune valeur")])
def test_reference_file_errors(tmp_path, content, message):
    path = make_example(tmp_path)
    (path.parent / "references" / "conductivite.txt").write_text(content)
    with pytest.raises(ConfigError, match=f"conductivite.txt : .*{message}"):
        load_config(path)
