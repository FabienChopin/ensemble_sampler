"""Lecture des fichiers de configuration : le YAML de l'inversion et calcul.yaml.

Les messages d'erreur disent où se trouve le problème.
"""
import math
import os
import re
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import yaml

from .data import Observations, load_series
from .prior import KERNELS, Curve, Prior, load_reference

CALCUL_FILE = "calcul.yaml"
SECTIONS = ("grilles", "parametres", "donnees", "esmda")
PRIOR_TYPES = {"entre": ("bas", "haut"), "reference_pourcent": ("fichier", "pourcent"),
               "reference_ecart": ("fichier", "ecart")}


class ConfigError(ValueError):
    """Erreur dans un fichier de configuration."""


# ---------------- outils ----------------

def _yaml(path):
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Fichier « {path} » introuvable.") from None
    except UnicodeDecodeError:
        raise ConfigError(f"Le fichier « {path} » n'est pas encodé en UTF-8.") from None
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"Impossible de lire « {path} » :\n{e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Le fichier « {path} » est vide ou mal structuré.")
    return raw


def _keys(where, d, *required):
    if not isinstance(d, dict):
        raise ConfigError(f"{where} : une liste de clés « nom: valeur » est attendue.")
    for k in d:
        if k not in required:
            hint = get_close_matches(str(k), required, n=1)
            hint = f"Vouliez-vous dire « {hint[0]} » ?" if hint else f"Clés possibles : {', '.join(required)}."
            raise ConfigError(f"{where} : clé « {k} » inconnue. {hint}")
    for k in required:
        if k not in d:
            raise ConfigError(f"{where} : la clé « {k} » est obligatoire.")


def _number(where, value, positive=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{where} : un nombre est attendu (reçu « {value} »).")
    if integer and int(value) != value:
        raise ConfigError(f"{where} : un nombre entier est attendu (reçu {value}).")
    if positive and not value > 0:
        raise ConfigError(f"{where} : doit être strictement positif (reçu {value}).")
    return int(value) if integer else float(value)


def _path(base_dir, value, where):
    """Chemin relatif au YAML ; ~ et $VAR acceptés."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} : un chemin est attendu (reçu « {value} »).")
    for name in re.findall(r"\$\{?(\w+)", value):
        if name not in os.environ:
            raise ConfigError(f"{where} : la variable d'environnement ${name} n'est pas définie.")
    return base_dir / os.path.expanduser(os.path.expandvars(value.strip()))


def _file(base_dir, value, where):
    path = _path(base_dir, value, where)
    if not path.is_file():
        raise ConfigError(f"{where} : fichier « {path} » introuvable.")
    return path


# ---------------- sections ----------------

def _grids(g):
    _keys("grilles", g, "temps", "temperature")
    _keys("grilles > temps", g["temps"], "fin", "points")
    _keys("grilles > temperature", g["temperature"], "min", "max", "points")
    t, T = g["temps"], g["temperature"]
    fin = _number("grilles > temps > fin", t["fin"], positive=True)
    lo, hi = _number("grilles > temperature > min", T["min"]), _number("grilles > temperature > max", T["max"])
    if hi <= lo:
        raise ConfigError(f"grilles > temperature : max ({hi}) doit être supérieur à min ({lo}).")
    n_t = _number("grilles > temps > points", t["points"], positive=True, integer=True)
    n_T = _number("grilles > temperature > points", T["points"], positive=True, integer=True)
    if min(n_t, n_T) < 2:
        raise ConfigError("grilles : il faut au moins 2 points par grille.")
    return {"temps": np.linspace(0.0, fin, n_t), "temperature": np.linspace(lo, hi, n_T)}


def _curve(name, p, grids, base_dir):
    where = f"parametres > {name}"
    if any(ch.isspace() for ch in name) or not name:
        raise ConfigError(f"{where} : un nom sans espace est attendu (les noms sont écrits dans parametres.txt).")
    _keys(where, p, "grille", "prior", "noyau", "longueur_correlation")
    if p["grille"] not in grids:
        raise ConfigError(f"{where} > grille : « {p['grille']} » inconnue. Choix possibles : {', '.join(grids)}.")
    if p["noyau"] not in KERNELS:
        raise ConfigError(f"{where} > noyau : « {p['noyau']} » inconnu. Choix possibles : {', '.join(KERNELS)}.")
    ell = _number(f"{where} > longueur_correlation", p["longueur_correlation"], positive=True)
    grid, pr = grids[p["grille"]], p["prior"]
    kind = pr.get("type") if isinstance(pr, dict) else None
    if kind not in PRIOR_TYPES:
        raise ConfigError(f"{where} > prior > type : « {kind} » inconnu. Choix possibles : {', '.join(PRIOR_TYPES)}.")
    _keys(f"{where} > prior", pr, "type", *PRIOR_TYPES[kind])
    w = f"{where} > prior"
    try:
        if kind == "entre":
            lo, hi = _number(f"{w} > bas", pr["bas"]), _number(f"{w} > haut", pr["haut"])
        else:
            ref = load_reference(_file(base_dir, pr["fichier"], f"{w} > fichier"), grid)
            if kind == "reference_pourcent":
                f = _number(f"{w} > pourcent", pr["pourcent"], positive=True) / 100
                lo, hi = ref * (1 - f), ref * (1 + f)
            else:
                e = _number(f"{w} > ecart", pr["ecart"], positive=True)
                lo, hi = ref - e, ref + e
        return Curve(name, p["grille"], grid, lo, hi, p["noyau"], ell)
    except ValueError as e:
        raise ConfigError(str(e)) from None


def _prior(raw, grids, base_dir):
    params = raw["parametres"]
    if not isinstance(params, dict) or not params:
        raise ConfigError("parametres : au moins un paramètre est attendu.")
    return Prior([_curve(str(name), p, grids, base_dir) for name, p in params.items()])


def _observations(donnees, t_grid, base_dir):
    if not isinstance(donnees, dict) or not donnees:
        raise ConfigError("donnees : au moins une série mesurée est attendue.")
    series = []
    for name, d in donnees.items():
        where = f"donnees > {name}"
        _keys(where, d, "fichier", "sigma", "position")
        sigma = _number(f"{where} > sigma", d["sigma"], positive=True)
        position = _number(f"{where} > position", d["position"])
        try:
            series.append(load_series(str(name), _file(base_dir, d["fichier"], f"{where} > fichier"),
                                      sigma, position, t_grid))
        except ValueError as e:
            raise ConfigError(str(e)) from None
    return Observations(series, t_grid)


def _settings(e, base_dir):
    _keys("esmda", e, "membres", "iterations", "graine", "dossier")
    ne = _number("esmda > membres", e["membres"], positive=True, integer=True)
    if ne < 2:
        raise ConfigError("esmda > membres : il faut au moins 2 membres.")
    graine = _number("esmda > graine", e["graine"], integer=True)
    if graine < 0:
        raise ConfigError(f"esmda > graine : un entier positif ou nul est attendu (reçu {graine}).")
    return {
        "membres": ne,
        "iterations": _number("esmda > iterations", e["iterations"], positive=True, integer=True),
        "graine": graine,
        "dossier": _path(base_dir, e["dossier"], "esmda > dossier").resolve(),
    }


# ---------------- points d'entrée ----------------

def load_parameters(path):
    """Seulement les grilles et le prior (pas de mesures) : (grilles, Prior)."""
    path = Path(path)
    raw = _yaml(path)
    for section in ("grilles", "parametres"):
        if section not in raw:
            raise ConfigError(f"Section « {section} » manquante dans « {path} ».")
    grids = _grids(raw["grilles"])
    return grids, _prior(raw, grids, path.parent)


def load_config(path):
    """Le YAML de l'inversion -> {'grilles', 'prior', 'donnees', 'esmda', 'chemin', 'empreinte'}."""
    path = Path(path)
    raw = _yaml(path)
    _keys(f"« {path} »", raw, *SECTIONS)
    grids = _grids(raw["grilles"])
    prior = _prior(raw, grids, path.parent)
    obs = _observations(raw["donnees"], grids["temps"], path.parent)
    # empreinte : ce qui détermine les résultats (YAML sans commentaires, fichiers lus)
    files = [c["prior"]["fichier"] for c in raw["parametres"].values() if "fichier" in c["prior"]]
    files += [d["fichier"] for d in raw["donnees"].values()]
    empreinte = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True) + "".join(
        f"\n--- {f}\n" + _path(path.parent, f, f).read_text(encoding="utf-8", errors="replace") for f in files
    )
    return {"grilles": grids, "prior": prior, "donnees": obs, "esmda": _settings(raw["esmda"], path.parent),
            "chemin": path.resolve(), "empreinte": empreinte}


def load_calcul(path):
    """calcul.yaml : les commandes shell qui font tourner le code pour un ensemble."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Fichier « {path} » introuvable. Il dit à esmda comment lancer le code de calcul "
                          f"(voir exemple/calcul.yaml).")
    raw = _yaml(path)
    _keys(path.name, raw, "commandes")
    cmds = raw["commandes"]
    cmds = [cmds] if isinstance(cmds, str) else cmds
    if not isinstance(cmds, list) or not cmds or not all(isinstance(c, str) and c.strip() for c in cmds):
        raise ConfigError(f"{path.name} > commandes : une liste de commandes shell non vides est attendue.")
    return {"commandes": cmds, "chemin": path.resolve()}
