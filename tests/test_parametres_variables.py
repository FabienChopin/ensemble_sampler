"""Nombre et noms de paramètres quelconques : de 1 à 50, sans rien changer au package."""
import shutil
import sys

import numpy as np
import pytest
import yaml

from esmda.config import load_config
from esmda.results import load
from esmda.workflow import run

from test_workflow import ROOT

sys.path.insert(0, str(ROOT / "exemple"))
from generer_donnees import generate  # noqa: E402
from simulateur_jouet import read_layout  # noqa: E402


def conductivity(name_of_file="references/conductivite.txt"):
    return {"grille": "temperature", "noyau": "gaussien", "longueur_correlation": 400.0,
            "prior": {"type": "reference_ecart", "fichier": name_of_file, "ecart": 1.0}}


def variant(tmp_path, parametres, membres=40):
    shutil.copytree(ROOT / "exemple", tmp_path / "ex", ignore=shutil.ignore_patterns("resultats", "*.png"))
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["parametres"] = parametres(raw["parametres"])
    raw["esmda"].update(membres=membres, iterations=2)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    generate(path, seed=1)                              # mesures et vérité pour CES paramètres
    return path


@pytest.mark.parametrize("parametres,names", [
    (lambda p: {"theta_0": conductivity()}, ["theta_0"]),
    (lambda p: {"terme_source": p["temperature_surface"], "theta_0": conductivity()}, ["terme_source", "theta_0"]),
    (lambda p: {"theta_1": conductivity(), "theta_2": conductivity()}, ["theta_1", "theta_2"]),
    (lambda p: {f"theta_{i}": conductivity() for i in range(50)}, [f"theta_{i}" for i in range(50)]),
])
def test_any_number_of_parameters(tmp_path, parametres, names):
    path = variant(tmp_path, parametres)
    cfg = load_config(path)
    run(cfg)
    root = cfg["esmda"]["dossier"]
    layout = read_layout(root / "parametres.txt")
    assert [p[0] for p in layout] == names
    assert sum(p[3] for p in layout) == cfg["prior"].size == np.load(root / "iteration_2" / "x_current.npy").shape[1]
    starts = [p[2] for p in layout]
    assert starts == sorted(starts) and starts[0] == 0
    r = load(cfg, path.parent / "mesures" / "parametres_vrais.npy")
    assert r["truth"].size == cfg["prior"].size
    G0, G1 = r["G_prior"], r["G_post"]
    rms = lambda G: np.sqrt(np.mean((G - cfg["donnees"].d_obs) ** 2 / cfg["donnees"].r_var))
    assert rms(G1) < rms(G0)                            # l'inversion rapproche des mesures


def test_layout_file_content(tmp_path):
    path = variant(tmp_path, lambda p: p)
    cfg = load_config(path)
    run(cfg)
    lines = (cfg["esmda"]["dossier"] / "parametres.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("#")
    assert lines[1:] == ["temperature_surface temps 0 601", "conductivite temperature 601 25"]
