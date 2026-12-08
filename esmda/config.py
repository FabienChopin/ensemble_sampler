"""Lecture du fichier de configuration YAML (sections grilles, parametres, donnees, esmda).

Tous les messages d'erreur sont en français et indiquent où se trouve le problème.
"""
import math
import os
import re
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import yaml

from .core import check_alphas
from .data import Observations, load_series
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
    try:
        finite = math.isfinite(value)
    except OverflowError:
        raise ConfigError(f"{where} : nombre trop grand (reçu {value}).") from None
    if not finite:
        raise ConfigError(f"{where} : un nombre fini est attendu (reçu {value}).")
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
        path = _existing_file(f"{where} > prior > fichier", base_dir, pr["fichier"])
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


# ---------------- données ----------------

def _resolve(base_dir, file, where="chemin"):
    """Chemin relatif au YAML ; ~ et $VAR / ${VAR} acceptés (variables définies uniquement)."""
    file = str(file)
    if re.search(r"\$\{[^}]*[:\-=?+][^}]*\}", file):
        raise ConfigError(
            f"{where} : « {file} » utilise une syntaxe shell (${{VAR:-défaut}}…) non prise en charge. "
            f"Écrivez $VAR, ${{VAR}} ou le chemin en entier."
        )
    for name in re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", file):
        if name not in os.environ:
            raise ConfigError(
                f"{where} : la variable d'environnement ${name} (dans « {file} ») n'est pas définie "
                f"dans ce terminal. Définissez-la (export …) ou écrivez le chemin en entier."
            )
    path = Path(os.path.expanduser(os.path.expandvars(file)))
    return path if path.is_absolute() else base_dir / path


def _existing_file(where, base_dir, value):
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} : un chemin de fichier est attendu (reçu « {value} »).")
    path = _resolve(base_dir, value, where)
    if not path.exists():
        raise ConfigError(f"{where} : « {path} » introuvable.")
    if not path.is_file():
        raise ConfigError(f"{where} : « {path} » n'est pas un fichier.")
    return path


def _read_data(cfg, t_grid, base_dir):
    if not isinstance(cfg, dict) or not cfg:
        raise ConfigError("donnees : au moins une série mesurée est attendue.")
    series = []
    for name, d in cfg.items():
        name = str(name)
        where = f"donnees > {name}"
        _keys(where, d, required=("fichier", "sigma", "position"))
        sigma = _number(f"{where} > sigma", d["sigma"], positive=True)
        position = _number(f"{where} > position", d["position"])
        path = _existing_file(f"{where} > fichier", base_dir, d["fichier"])
        try:
            series.append(load_series(name, path, sigma, position, t_grid))
        except ValueError as e:
            raise ConfigError(str(e)) from None
    try:
        return Observations(series, t_grid)
    except ValueError as e:
        raise ConfigError(f"donnees : {e}") from None


# ---------------- réglages ES-MDA ----------------

def _read_esmda(cfg, base_dir):
    if isinstance(cfg, dict) and "simulation" in cfg:
        raise ConfigError(
            "esmda > simulation : cette clé n'existe plus. La façon de lancer le code de calcul "
            "est dans un fichier à part, calcul.yaml, à côté de ce fichier (voir exemple/calcul.yaml). "
            "Supprimez la ligne « simulation »."
        )
    _keys("esmda", cfg, required=("membres", "iterations", "graine", "dossier"))
    ne = _number("esmda > membres", cfg["membres"], positive=True, integer=True)
    if ne < 2:
        raise ConfigError("esmda > membres : il faut au moins 2 membres.")
    na = _number("esmda > iterations", cfg["iterations"], positive=True, integer=True)
    alphas = check_alphas([float(na)] * na).tolist()          # alpha constant = nombre d'itérations
    seed = _number("esmda > graine", cfg["graine"], integer=True)
    if seed < 0:
        raise ConfigError(f"esmda > graine : doit être un entier positif ou nul (reçu {seed}).")
    if not isinstance(cfg["dossier"], str) or not cfg["dossier"].strip():
        raise ConfigError("esmda > dossier : un chemin de dossier est attendu, par exemple « resultats ».")
    return {
        "membres": ne, "iterations": na, "alphas": alphas, "graine": seed,
        "dossier": _resolve(base_dir, cfg["dossier"].strip(), "esmda > dossier").resolve(),
    }


# ---------------- point d'entrée ----------------

def _read_grids_and_prior(raw, path):
    grids = _read_grids(raw["grilles"])
    params = raw["parametres"]
    if not isinstance(params, dict) or not params:
        raise ConfigError("parametres : au moins un paramètre est attendu.")
    for name in params:
        if not str(name).strip() or any(ch.isspace() for ch in str(name)):
            raise ConfigError(
                f"parametres : le nom « {name} » contient un espace. Utilisez par exemple « _ » "
                f"(les noms sont écrits dans parametres.txt, séparés par des espaces)."
            )
    curves = [_read_parameter(str(name), p, grids, path.parent) for name, p in params.items()]
    for c, p in zip(curves, params.values()):
        c.grid_name = p["grille"]
    try:
        return grids, Prior(curves)
    except ValueError as e:
        raise ConfigError(f"parametres : {e}") from None


def load_parameters(path):
    """Lit seulement les sections « grilles » et « parametres » (pas les mesures).

    Sert à fabriquer des données synthétiques avant que les fichiers de mesures existent.
    Renvoie (grilles, prior).
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"Impossible de lire « {path} » : {e}") from None
    for section in ("grilles", "parametres"):
        if not isinstance(raw, dict) or section not in raw:
            raise ConfigError(f"Section « {section} » manquante dans « {path} ».")
    return _read_grids_and_prior(raw, path)


def _read_yaml(path):
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"Fichier de configuration « {path} » introuvable.") from None
    except UnicodeDecodeError:
        raise ConfigError(f"Le fichier « {path} » n'est pas encodé en UTF-8. Enregistrez-le en UTF-8.") from None
    except OSError as e:
        raise ConfigError(f"Impossible de lire « {path} » : {e.strerror or e}.") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"Le fichier « {path} » n'est pas un YAML valide :\n{e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Le fichier « {path} » est vide ou mal structuré.")
    return raw


CALCUL_FILE = "calcul.yaml"


def load_calcul(path):
    """Lit le fichier qui branche le code de calcul (calcul.yaml) : la liste des commandes shell
    à exécuter pour chaque ensemble. Renvoie {'commandes': [...], 'chemin': Path}."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(
            f"Fichier « {path} » introuvable. Il dit à esmda comment lancer le code de calcul ; "
            f"il est écrit une fois pour toutes par qui installe le code (voir exemple/calcul.yaml)."
        )
    raw = _read_yaml(path)
    _keys(str(path.name), raw, required=("commandes",))
    cmds = raw["commandes"]
    if isinstance(cmds, str):
        cmds = [cmds]
    if not isinstance(cmds, list) or not cmds or not all(isinstance(c, str) and c.strip() for c in cmds):
        raise ConfigError(f"{path.name} > commandes : une liste de commandes shell (non vides) est attendue.")
    return {"commandes": cmds, "chemin": path.resolve()}


def load_config(path):
    """Lit le YAML et renvoie {'grilles', 'prior', 'donnees', 'esmda', 'brut', 'chemin', 'fichiers'}."""
    path = Path(path)
    raw = _read_yaml(path)
    for section in ("grilles", "parametres", "donnees", "esmda"):
        if section not in raw:
            raise ConfigError(f"Section « {section} » manquante dans « {path} ».")

    grids, prior = _read_grids_and_prior(raw, path)
    params = raw["parametres"]
    unknown = [k for k in raw if k not in ("grilles", "parametres", "donnees", "esmda")]
    if unknown:
        raise ConfigError(
            f"Section(s) inconnue(s) : {', '.join(map(str, unknown))}. "
            f"Sections possibles : grilles, parametres, donnees, esmda."
        )
    observations = _read_data(raw["donnees"], grids["temps"], path.parent)
    settings = _read_esmda(raw["esmda"], path.parent)
    files = [path]
    files += [_resolve(path.parent, p["prior"]["fichier"]) for p in params.values() if "fichier" in p["prior"]]
    files += [_resolve(path.parent, d["fichier"]) for d in raw["donnees"].values()]
    return {
        "grilles": grids, "prior": prior, "donnees": observations, "esmda": settings,
        "brut": raw, "chemin": path.resolve(), "fichiers": files,
    }
