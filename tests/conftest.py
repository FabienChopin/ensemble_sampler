"""Décor commun des tests : réglages d'exécution et petits cas d'inversion.

Les aides ci-dessous construisent un décor ; elles ne vérifient rien. Ce qu'un test vérifie,
et les valeurs dont son résultat dépend, sont écrits dans le test lui-même.
"""
import os  # noqa: I001
# Avant numpy : un fil de calcul par processus. Les tests tournent déjà sur tous les cœurs
# (pytest-xdist) ; sans cette limite, chaque processus lancerait un fil par cœur.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# Jamais de fenêtre pendant les tests, quel que soit leur ordre : matplotlib en mode fichier.
os.environ["MPLBACKEND"] = "agg"

import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exemple"))


def cas(tmp_path, parametres, sorties, modele, membres=10, iterations=2, fichiers=None, abscisses="", graine=1):
    """Un petit cas complet dans tmp_path/cas : config.yaml, fichiers annexes, et un code de
    calcul « modele.py » dont `modele` est la dernière ligne (p = parametres.npz, d = dossier).

    abscisses, parametres, sorties : texte YAML des sections, indenté de deux espaces.
    fichiers : {nom: contenu} écrits à côté du YAML (mesures, références).
    Renvoie le chemin du YAML.
    """
    ex = tmp_path / "cas"
    ex.mkdir(parents=True)
    for nom, contenu in (fichiers or {}).items():
        (ex / nom).write_text(contenu, encoding="utf-8")
    (ex / "config.yaml").write_text(
        (f"abscisses:\n{abscisses}" if abscisses else "") + f"parametres:\n{parametres}sorties:\n{sorties}"
        f"esmda: {{membres: {membres}, iterations: {iterations}, graine: {graine}, dossier: resultats}}\n",
        encoding="utf-8")
    (ex / "modele.py").write_text(
        "import sys\nimport numpy as np\nd = sys.argv[1]\np = np.load(d + '/parametres.npz')\n" + modele + "\n",
        encoding="utf-8")
    commandes(ex / "config.yaml", 'python3 modele.py "$DOSSIER"')
    return ex / "config.yaml"


def commandes(config, *lignes):
    """Écrit calcul.yaml à côté du YAML de l'inversion."""
    (config.parent / "calcul.yaml").write_text(yaml.safe_dump({"commandes": list(lignes)}), encoding="utf-8")


def tableaux(dossier):
    """Tous les tableaux des .npy et .npz d'un dossier : {chemin[:clé]: tableau}."""
    out = {}
    for p in sorted(Path(dossier).rglob("*.np[yz]")):
        nom = p.relative_to(dossier).as_posix()
        if p.suffix == ".npy":
            out[nom] = np.load(p)
        else:
            with np.load(p) as f:
                out.update({f"{nom}:{k}": f[k] for k in f})
    return out


def copie_exemple(tmp_path, membres, iterations, edit=None):
    """Copie exemple/ dans tmp_path/ex avec membres et iterations donnés ; edit(dict YAML) optionnel.
    Réservé aux tests de l'exemple (test_exemple.py, test_non_regression.py)."""
    shutil.copytree(ROOT / "exemple", tmp_path / "ex", ignore=shutil.ignore_patterns("resultats", "*.png"))
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"].update(membres=membres, iterations=iterations)
    if edit:
        edit(raw)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path
