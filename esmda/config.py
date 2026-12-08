"""Lecture du fichier de configuration YAML (sections « grilles » et « parametres »).

Tous les messages d'erreur sont en français et indiquent où se trouve le problème.
"""
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import yaml

from .prior import KERNELS, Prior, around_reference_abs, around_reference_percent, between, load_reference


class ConfigError(ValueError):
    """Erreur dans le fichier de configuration."""


PRIOR_TYPES = {
    "entre": ("bas", "haut"),
    "reference_pourcent": ("fichier", "pourcent"),
    "reference_ecart": ("fichier", "ecart"),
}


# ---------------- outils de vérification ----------------

def _keys(where, d, required, optional=()):
    if not isinstance(d, dict):
        raise ConfigError(f"{where} : une liste de clés « nom: valeur » est attendue.")
    allowed = set(required) | set(optional)
    for k in d:
        if k not in allowed:
            hint = get_close_matches(str(k), allowed, n=1)
            hint = f" Vouliez-vous dire « {hint[0]} » ?" if hint else f" Clés possibles : {', '.join(sorted(allowed))}."
            raise ConfigError(f"{where} : clé « {k} » inconnue.{hint}")
    for k in required:
        if k not in d:
            raise ConfigError(f"{where} : la clé « {k} » est obligatoire.")


def _number(where, value, positive=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} : un nombre est attendu (reçu « {value} »).")
    if integer and int(value) != value:
        raise ConfigError(f"{where} : un nombre entier est attendu (reçu {value}).")
    if positive and not value > 0:
        raise ConfigError(f"{where} : doit être strictement positif (reçu {value}).")
    return int(value) if integer else float(value)


# ---------------- grilles ----------------

def _read_grids(cfg):
    _keys("grilles", cfg, required=("temps", "temperature"))
    t = cfg["temps"]
    _keys("grilles > temps", t, required=("fin", "points"))
    t_end = _number("grilles > temps > fin", t["fin"], positive=True)
    n_t = _number("grilles > temps > points", t["points"], positive=True, integer=True)

    T = cfg["temperature"]
    _keys("grilles > temperature", T, required=("min", "max", "points"))
    T_min = _number("grilles > temperature > min", T["min"])
    T_max = _number("grilles > temperature > max", T["max"])
    n_T = _number("grilles > temperature > points", T["points"], positive=True, integer=True)
    if T_max <= T_min:
        raise ConfigError(f"grilles > temperature : max ({T_max}) doit être supérieur à min ({T_min}).")
    if n_t < 2 or n_T < 2:
        raise ConfigError("grilles : il faut au moins 2 points par grille.")
    return {"temps": np.linspace(0.0, t_end, n_t), "temperature": np.linspace(T_min, T_max, n_T)}


# ---------------- paramètres ----------------

def _read_parameter(name, p, grids, base_dir):
    where = f"parametres > {name}"
    _keys(where, p, required=("grille", "prior", "noyau", "longueur_correlation"))
    if p["grille"] not in grids:
        raise ConfigError(f"{where} > grille : « {p['grille']} » inconnue. Choix possibles : {', '.join(grids)}.")
    grid = grids[p["grille"]]
    if p["noyau"] not in KERNELS:
        raise ConfigError(f"{where} > noyau : « {p['noyau']} » inconnu. Choix possibles : {', '.join(KERNELS)}.")
    ell = _number(f"{where} > longueur_correlation", p["longueur_correlation"], positive=True)

    pr = p["prior"]
    if not isinstance(pr, dict) or "type" not in pr:
        raise ConfigError(f"{where} > prior : la clé « type » est obligatoire ({', '.join(PRIOR_TYPES)}).")
    kind = pr["type"]
    if kind not in PRIOR_TYPES:
        raise ConfigError(f"{where} > prior > type : « {kind} » inconnu. Choix possibles : {', '.join(PRIOR_TYPES)}.")
    _keys(f"{where} > prior", pr, required=("type",) + PRIOR_TYPES[kind])

    try:
        if kind == "entre":
            A = _number(f"{where} > prior > bas", pr["bas"])
            B = _number(f"{where} > prior > haut", pr["haut"])
            return between(name, grid, A, B, ell, p["noyau"])
        path = Path(pr["fichier"])
        if not path.is_absolute():
            path = base_dir / path
        if not path.exists():
            raise ConfigError(f"{where} > prior > fichier : « {path} » introuvable.")
        ref = load_reference(path, grid)
        if kind == "reference_pourcent":
            pct = _number(f"{where} > prior > pourcent", pr["pourcent"], positive=True)
            return around_reference_percent(name, grid, ref, pct, ell, p["noyau"])
        delta = _number(f"{where} > prior > ecart", pr["ecart"], positive=True)
        return around_reference_abs(name, grid, ref, delta, ell, p["noyau"])
    except ConfigError:
        raise
    except ValueError as e:                       # erreurs de prior.py, déjà en français
        raise ConfigError(str(e)) from None


# ---------------- point d'entrée ----------------

def load_config(path):
    """Lit le YAML et renvoie {'grilles': {...}, 'prior': Prior, 'brut': dict}."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Fichier de configuration « {path} » introuvable.") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"Le fichier « {path} » n'est pas un YAML valide :\n{e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Le fichier « {path} » est vide ou mal structuré.")
    for section in ("grilles", "parametres"):
        if section not in raw:
            raise ConfigError(f"Section « {section} » manquante dans « {path} ».")

    grids = _read_grids(raw["grilles"])
    params = raw["parametres"]
    if not isinstance(params, dict) or not params:
        raise ConfigError("parametres : au moins un paramètre est attendu.")
    curves = [_read_parameter(name, p, grids, path.parent) for name, p in params.items()]
    return {"grilles": grids, "prior": Prior(curves), "brut": raw}
