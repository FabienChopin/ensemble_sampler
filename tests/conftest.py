import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exemple"))


def make_example(tmp_path, edit=None, **esmda):
    """Copie l'exemple dans tmp_path (petit ensemble), applique edit(dict YAML), renvoie le YAML."""
    shutil.copytree(ROOT / "exemple", tmp_path / "ex", ignore=shutil.ignore_patterns("resultats", "*.png"))
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"].update({"membres": 60, "iterations": 2, **esmda})
    if edit:
        edit(raw)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def set_commands(path, *commands):
    (path.parent / "calcul.yaml").write_text(yaml.safe_dump({"commandes": list(commands)}), encoding="utf-8")


def npy_files(root):
    """Tous les tableaux des .npy et .npz du dossier : {chemin[:clé]: tableau}."""
    out = {}
    for p in sorted(Path(root).rglob("*.np[yz]")):
        name = p.relative_to(root).as_posix()
        if p.suffix == ".npy":
            out[name] = np.load(p)
        else:
            with np.load(p) as f:
                out.update({f"{name}:{k}": f[k] for k in f})
    return out
