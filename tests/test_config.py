import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from esmda.config import ConfigError, load_config  # noqa: E402

EXAMPLE = ROOT / "exemple" / "config.yaml"


def test_example_config_loads():
    c = load_config(EXAMPLE)
    assert list(c["donnees"].slices) == ["temperature_de_surface", "thermocouple_1", "thermocouple_2",
                                         "thermocouple_arriere"]
    assert c["donnees"].size == c["donnees"].d_obs.size == c["donnees"].r_var.size
    e = c["esmda"]
    assert (e["membres"], e["iterations"], e["alphas"], e["graine"]) == (1000, 4, [4.0] * 4, 12345)
    assert e["dossier"] == EXAMPLE.parent / "resultats"
    assert e["simulation"] == "{python} simulateur_jouet.py {dossier}"
    assert [s.position for s in c["donnees"].series] == [0.0, 0.0025, 0.005, 0.010]
    p = c["prior"]
    assert p.size == 601 + 25
    assert list(p.slices) == ["temperature_surface", "conductivite"]
    assert [cv.grid_name for cv in p.curves] == ["temps", "temperature"]
    assert [cv.kernel for cv in p.curves] == ["matern52", "gaussien"]
    X = p.to_physical(p.sample_u(20, np.random.default_rng(0)))
    assert np.all(X > 0)


def _variant(tmp_path, edit):
    """Copie l'exemple dans tmp_path, applique edit(dict), renvoie le chemin du YAML."""
    shutil.copytree(ROOT / "exemple", tmp_path / "ex")
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit(raw)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("edit,message", [
    (lambda r: r["parametres"]["conductivite"].update(noyau="cubique"), "noyau : « cubique » inconnu"),
    (lambda r: r["parametres"]["conductivite"].pop("noyau"), "« noyau » est obligatoire"),
    (lambda r: r["parametres"]["conductivite"].pop("longueur_correlation"), "« longueur_correlation » est obligatoire"),
    (lambda r: r["parametres"]["conductivite"].update(longeur_correlation=3), "Vouliez-vous dire « longueur_correlation »"),
    (lambda r: r["parametres"]["temperature_surface"].update(prior={"type": "entre", "bas": 0, "haut": 5}),
     "strictement positif"),
    (lambda r: r["parametres"].update({"ma conductivite": r["parametres"]["conductivite"]}), "contient un espace"),
    (lambda r: r["parametres"]["conductivite"]["prior"].update(ecart=100), "strictement positif"),
    (lambda r: r["parametres"]["conductivite"]["prior"].update(fichier="absent.txt"), "introuvable"),
    (lambda r: r["parametres"]["conductivite"]["prior"].update(type="normal"), "type : « normal » inconnu"),
    (lambda r: r["parametres"]["conductivite"].update(grille="espace"), "grille : « espace » inconnue"),
    (lambda r: r["grilles"]["temperature"].update(min=2000), "max"),
    (lambda r: r["grilles"]["temperature"].update(max=3000), "couvrir toute la grille"),
    (lambda r: r["grilles"]["temps"].update(points=10.5), "entier"),
    (lambda r: r["grilles"]["temps"].update(fin=6.0), "Augmentez « grilles > temps > fin »"),
    (lambda r: r["donnees"]["temperature_de_surface"].update(sigma=-1), "sigma : doit être strictement positif"),
    (lambda r: r["donnees"]["temperature_de_surface"].pop("sigma"), "« sigma » est obligatoire"),
    (lambda r: r["donnees"]["temperature_de_surface"].update(fichier="x.txt"), "introuvable"),
    (lambda r: r.update(donnees={}), "au moins une série"),
    (lambda r: r["esmda"].update(iterations=0), "iterations : doit être strictement positif"),
    (lambda r: r["esmda"].update(iterations=2.5), "entier"),
    (lambda r: r["esmda"].update(alphas=[4, 4, 4, 4]), "Vouliez-vous dire « iterations »|clé « alphas » inconnue"),
    (lambda r: r["donnees"]["temperature_de_surface"].pop("position"), "« position » est obligatoire"),
    (lambda r: r["donnees"]["temperature_de_surface"].update(position="surface"), "un nombre est attendu"),
    (lambda r: r["esmda"].update(membres=1), "au moins 2 membres"),
    (lambda r: r["esmda"].update(graine=1.5), "entier"),
    (lambda r: r["esmda"].pop("graine"), "« graine » est obligatoire"),
    (lambda r: r.pop("esmda"), "Section « esmda » manquante"),
    (lambda r: r["esmda"].pop("simulation"), "« simulation » est obligatoire"),
    (lambda r: r["esmda"].update(simulation="bash lancer.sh"), "contenant « {dossier} »"),
    (lambda r: r["esmda"].pop("dossier"), "« dossier » est obligatoire"),
    (lambda r: r["esmda"].update(dossier=""), "chemin de dossier"),
    (lambda r: r["esmda"].update(simulation='bash lancer.sh "{dossier}"'), "n'entourez pas"),
    (lambda r: r["esmda"].update(simulation="bash lancer.sh '{dossier}' {python}"), "n'entourez pas"),
    (lambda r: r["esmda"].update(membres=float("inf")), "nombre fini"),
    (lambda r: r["esmda"].update(graine=float("nan")), "nombre fini"),
    (lambda r: r["donnees"]["thermocouple_1"].update(position=float("nan")), "nombre fini"),
    (lambda r: r["donnees"]["thermocouple_1"].update(fichier=12), "chemin de fichier"),
    (lambda r: r["donnees"]["thermocouple_1"].update(fichier="mesures"), "n'est pas un fichier"),
    (lambda r: r["parametres"]["conductivite"]["prior"].update(fichier=["a"]), "chemin de fichier"),
    (lambda r: r["esmda"].update(simulation="sh -c '{python} sim.py {dossier}'"), "n'entourez pas"),
    (lambda r: r["esmda"].update(simulation='bash lancer.sh "{dossier}/sous"'), "n'entourez pas"),
    (lambda r: r["esmda"].update(graine=10**400), "trop grand"),
    (lambda r: r.update(donnees={1: r["donnees"]["thermocouple_1"], "1": r["donnees"]["thermocouple_2"]}), "en double"),
    (lambda r: r.update(divers=1), "Section\\(s\\) inconnue"),
])
def test_config_errors_are_explicit(tmp_path, edit, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_variant(tmp_path, edit))


def test_missing_file():
    with pytest.raises(ConfigError, match="introuvable"):
        load_config("nexiste_pas.yaml")


def test_shell_default_syntax_and_undefined_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("ESMDA_TEST_DEF", str(tmp_path))
    monkeypatch.delenv("ESMDA_TEST_ABSENTE", raising=False)
    cases = [
        ("${ESMDA_TEST_DEF:-/tmp}/inv", "non prise en charge"),
        ("$ESMDA_TEST_ABSENTE/inv", r"\$ESMDA_TEST_ABSENTE"),
    ]
    for dossier, message in cases:
        path = _variant(tmp_path / dossier.replace("$", "").replace("{", "").replace("}", "").replace(":", "")
                        .replace("/", "_"), lambda r: r["esmda"].update(dossier=dossier))
        with pytest.raises(ConfigError, match=message):
            load_config(path)


def test_work_folder_is_stripped(tmp_path):
    path = _variant(tmp_path, lambda r: r["esmda"].update(dossier="  resultats "))
    assert load_config(path)["esmda"]["dossier"].name == "resultats"
