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
    p = c["prior"]
    assert p.size == 1001 + 3 * 49
    assert list(p.slices) == ["terme_source", "theta_0", "theta_1", "theta_2"]
    assert [cv.kernel for cv in p.curves] == ["matern52", "gaussien", "gaussien", "gaussien"]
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
    (lambda r: r["parametres"]["theta_0"].update(noyau="cubique"), "noyau : « cubique » inconnu"),
    (lambda r: r["parametres"]["theta_0"].pop("noyau"), "« noyau » est obligatoire"),
    (lambda r: r["parametres"]["theta_0"].pop("longueur_correlation"), "« longueur_correlation » est obligatoire"),
    (lambda r: r["parametres"]["theta_0"].update(longeur_correlation=3), "Vouliez-vous dire « longueur_correlation »"),
    (lambda r: r["parametres"]["terme_source"]["prior"].update(bas=0), "strictement positif"),
    (lambda r: r["parametres"]["theta_1"]["prior"].update(ecart=100), "strictement positif"),
    (lambda r: r["parametres"]["theta_0"]["prior"].update(fichier="absent.txt"), "introuvable"),
    (lambda r: r["parametres"]["theta_0"]["prior"].update(type="normal"), "type : « normal » inconnu"),
    (lambda r: r["parametres"]["theta_0"].update(grille="espace"), "grille : « espace » inconnue"),
    (lambda r: r["grilles"]["temperature"].update(min=2000), "max"),
    (lambda r: r["grilles"]["temperature"].update(max=3000), "couvrir toute la grille"),
    (lambda r: r["grilles"]["temps"].update(points=10.5), "entier"),
])
def test_config_errors_are_explicit(tmp_path, edit, message):
    with pytest.raises(ConfigError, match=message):
        load_config(_variant(tmp_path, edit))


def test_missing_file():
    with pytest.raises(ConfigError, match="introuvable"):
        load_config("nexiste_pas.yaml")
