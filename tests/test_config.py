import pytest
from conftest import ROOT, make_example

from esmda.config import ConfigError, load_calcul, load_config


def test_example_config():
    c = load_config(ROOT / "exemple" / "config.yaml")
    assert [s.name for s in c["donnees"].series] == ["temperature_de_surface", "thermocouple_1",
                                                     "thermocouple_2", "thermocouple_arriere"]
    assert [s.position for s in c["donnees"].series] == [0.0, 0.0025, 0.005, 0.010]
    assert list(c["prior"].slices) == ["temperature_surface", "conductivite"] and c["prior"].size == 626
    assert c["esmda"] == {"membres": 1000, "iterations": 4, "graine": 12345,
                          "dossier": ROOT / "exemple" / "resultats"}
    assert load_calcul(ROOT / "exemple" / "calcul.yaml")["commandes"] == ['python3 simulateur_jouet.py "$DOSSIER"']


P = lambda r: r["parametres"]["conductivite"]                         # noqa: E731


@pytest.mark.parametrize("edit,message", [
    (lambda r: P(r).update(noyau="cubique"), "noyau : « cubique » inconnu"),
    (lambda r: P(r).pop("longueur_correlation"), "« longueur_correlation » est obligatoire"),
    (lambda r: P(r).update(longeur_correlation=3), "Vouliez-vous dire « longueur_correlation »"),
    (lambda r: P(r).update(grille="espace"), "grille : « espace » inconnue"),
    (lambda r: P(r)["prior"].update(type="normal"), "type : « normal » inconnu"),
    (lambda r: P(r)["prior"].update(ecart=100), "strictement positif"),
    (lambda r: P(r)["prior"].update(fichier="absent.txt"), "introuvable"),
    (lambda r: r["parametres"].update({"ma conductivite": P(r)}), "sans espace"),
    (lambda r: r["grilles"]["temperature"].update(max=3000), "couvrir toute la grille"),
    (lambda r: r["grilles"]["temps"].update(points=10.5), "entier"),
    (lambda r: r["grilles"]["temps"].update(fin=6.0), "Augmentez « grilles > temps > fin »"),
    (lambda r: r["donnees"]["thermocouple_1"].update(sigma=-1), "strictement positif"),
    (lambda r: r["donnees"]["thermocouple_1"].pop("position"), "« position » est obligatoire"),
    (lambda r: r["esmda"].update(membres=1), "au moins 2 membres"),
    (lambda r: r["esmda"].update(simulation="x"), "clé « simulation » inconnue"),
    (lambda r: r["esmda"].update(dossier="$ESMDA_VARIABLE_ABSENTE/inv"), "ESMDA_VARIABLE_ABSENTE n'est pas définie"),
    (lambda r: r.pop("esmda"), "« esmda » est obligatoire"),
    (lambda r: r.update(divers=1), "clé « divers » inconnue"),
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
