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

from .data import Observations, Series, load_series
from .prior import KERNELS, LAWS, Z95, Parameter, Prior, load_reference

CALCUL_FILE = "calcul.yaml"


class ConfigError(ValueError):
    """Erreur dans un fichier de configuration."""


# ---------------- outils ----------------

class _Loader(yaml.SafeLoader):
    """YAML sûr, qui lit aussi 1e6 et 1.0e6 comme des nombres (YAML 1.1 exige 1.0e+6)."""


_Loader.add_implicit_resolver("tag:yaml.org,2002:float",
                              re.compile(r"^[-+]?(?:[0-9][0-9_]*)?(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
                              list("-+0123456789."))


def _yaml(path):
    try:
        raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    except FileNotFoundError:
        raise ConfigError(f"Fichier « {path} » introuvable.") from None
    except UnicodeDecodeError:
        raise ConfigError(f"Le fichier « {path} » n'est pas encodé en UTF-8.") from None
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"Impossible de lire « {path} » :\n{e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Le fichier « {path} » est vide ou mal structuré.")
    return raw


def _keys(where, d, *required, optional=()):
    if not isinstance(d, dict):
        raise ConfigError(f"{where} : une liste de clés « nom: valeur » est attendue.")
    allowed = required + tuple(optional)
    for k in d:
        if k not in allowed:
            hint = get_close_matches(str(k), allowed, n=1)
            hint = f"Vouliez-vous dire « {hint[0]} » ?" if hint else f"Clés possibles : {', '.join(allowed)}."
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

def _abscissas(a):
    if not isinstance(a, dict):
        raise ConfigError("abscisses : une liste « nom: {debut, fin, points} » est attendue.")
    out = {}
    for name, g in a.items():
        where = f"abscisses > {name}"
        _keys(where, g, "debut", "fin", "points")
        lo, hi = _number(f"{where} > debut", g["debut"]), _number(f"{where} > fin", g["fin"])
        n = _number(f"{where} > points", g["points"], positive=True, integer=True)
        if hi <= lo or n < 2:
            raise ConfigError(f"{where} : fin doit dépasser debut, et il faut au moins 2 points.")
        out[str(name)] = np.linspace(lo, hi, n)
    return out


def _band(where, b, grid, base_dir, law):
    """bande : {entre: [a, b]} | {reference: fichier, pourcent: x} | {reference: fichier, ecart: x}
    | {moyenne: μ, ecart_type: σ} (loi normale seulement : bande [μ - Z95 σ, μ + Z95 σ])."""
    if isinstance(b, dict) and "entre" not in b and ("moyenne" in b or "ecart_type" in b):
        _keys(where, b, "moyenne", "ecart_type")
        if law != "normale":
            raise ConfigError(f"{where} : moyenne / ecart_type n'est accepté que pour la loi normale ; "
                              f"pour la loi {law}, écrivez bande: {{entre: [bas, haut]}}.")
        mu = _number(f"{where} > moyenne", b["moyenne"])
        sd = _number(f"{where} > ecart_type", b["ecart_type"], positive=True)
        return mu - Z95 * sd, mu + Z95 * sd
    if isinstance(b, dict) and "entre" in b:
        _keys(where, b, "entre")
        if not isinstance(b["entre"], list) or len(b["entre"]) != 2:
            raise ConfigError(f"{where} > entre : deux nombres [bas, haut] sont attendus.")
        return [_number(f"{where} > entre", v) for v in b["entre"]]
    kind = "pourcent" if isinstance(b, dict) and "pourcent" in b else "ecart"
    _keys(where, b, "reference", kind)
    if grid is None:
        raise ConfigError(f"{where} : une référence n'a de sens que pour une courbe ; pour un scalaire, "
                          f"écrivez bande: {{entre: [bas, haut]}}.")
    ref = load_reference(_file(base_dir, b["reference"], f"{where} > reference"), grid)
    v = _number(f"{where} > {kind}", b[kind], positive=True)
    return (ref * (1 - v / 100), ref * (1 + v / 100)) if kind == "pourcent" else (ref - v, ref + v)


def _name(where, name):
    """Nom de paramètre ou de série : sans espace ni point (« nom.abscisse » est réservé)."""
    if not isinstance(name, str) or not name or any(ch.isspace() or ch == "." for ch in name):
        raise ConfigError(f"{where} : un nom sans espace ni point est attendu (reçu « {name} »).")


def _choice(where, value, choices, genre="inconnu"):
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(f"{where} : « {value} » {genre}. Choix possibles : {', '.join(choices) or 'aucun'}.")


def _parameter(name, p, abscissas, base_dir):
    where = f"parametres > {name}"
    _name(where, name)
    curve = isinstance(p, dict) and "abscisse" in p
    _keys(where, p, *(("abscisse", "loi", "bande", "noyau", "longueur_correlation") if curve else ("loi", "bande")))
    _choice(f"{where} > loi", p["loi"], LAWS, "inconnue")
    grid = kernel = ell = None
    if curve:
        _choice(f"{where} > abscisse", p["abscisse"], abscissas, "inconnue")
        _choice(f"{where} > noyau", p["noyau"], KERNELS)
        grid, kernel = abscissas[p["abscisse"]], p["noyau"]
        ell = _number(f"{where} > longueur_correlation", p["longueur_correlation"], positive=True)
    try:
        lo, hi = _band(f"{where} > bande", p["bande"], grid, base_dir, p["loi"])
        return Parameter(name, p["loi"], lo, hi, grid, kernel, ell, p.get("abscisse", ""))
    except ValueError as e:
        raise ConfigError(str(e)) from None


def _prior(raw, base_dir):
    abscissas = _abscissas(raw.get("abscisses", {}))
    params = raw["parametres"]
    if not isinstance(params, dict) or not params:
        raise ConfigError("parametres : au moins un paramètre est attendu.")
    return Prior([_parameter(str(name), p, abscissas, base_dir) for name, p in params.items()])


def _observations(sorties, base_dir):
    if not isinstance(sorties, dict) or not sorties:
        raise ConfigError("sorties : au moins une série mesurée est attendue.")
    series = []
    for name, d in sorties.items():
        where = f"sorties > {name}"
        _name(where, name)
        _keys(where, d, "sigma", optional=("mesures", "valeur"))
        if ("mesures" in d) == ("valeur" in d):
            raise ConfigError(f"{where} : donnez soit « mesures » (fichier d'une courbe mesurée), "
                              f"soit « valeur » (une mesure scalaire).")
        sigma = d["sigma"]
        if sigma == "derniere_colonne" and "mesures" in d:
            sigma = None                                  # lu dans le fichier
        elif isinstance(sigma, str):
            raise ConfigError(f"{where} > sigma : « {sigma} » non reconnu. Valeurs acceptées : un nombre "
                              f"(même sigma pour toute la série) ou « derniere_colonne » (sigma de chaque "
                              f"mesure, en dernière colonne du fichier de mesures)." if "mesures" in d else
                              f"{where} > sigma : un nombre est attendu pour une mesure scalaire (reçu « {sigma} »).")
        else:
            sigma = _number(f"{where} > sigma", sigma, positive=True)
        if "valeur" in d:
            series.append(Series(str(name), None, np.array([_number(f"{where} > valeur", d["valeur"])]), sigma))
            continue
        try:
            series.append(load_series(str(name), _file(base_dir, d["mesures"], f"{where} > mesures"), sigma))
        except ValueError as e:
            raise ConfigError(str(e)) from None
    return Observations(series)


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

def load_prior(path):
    """Seulement les abscisses et les paramètres (pas de mesures) : sert à fabriquer des données."""
    path = Path(path)
    raw = _yaml(path)
    if "parametres" not in raw:
        raise ConfigError(f"Section « parametres » manquante dans « {path} ».")
    return _prior(raw, path.parent)


def load_config(path):
    """Le YAML de l'inversion -> {'prior', 'sorties', 'esmda', 'chemin', 'empreinte'}."""
    path = Path(path)
    raw = _yaml(path)
    _keys(f"« {path} »", raw, "parametres", "sorties", "esmda", optional=("abscisses",))
    prior = _prior(raw, path.parent)
    obs = _observations(raw["sorties"], path.parent)
    # empreinte : ce qui détermine les résultats (YAML sans commentaires, fichiers lus)
    files = [p["bande"]["reference"] for p in raw["parametres"].values() if "reference" in p["bande"]]
    files += [d["mesures"] for d in raw["sorties"].values() if "mesures" in d]
    empreinte = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True) + "".join(
        f"\n--- {f}\n" + _path(path.parent, f, f).read_text(encoding="utf-8", errors="replace") for f in files
    )
    return {"prior": prior, "sorties": obs, "esmda": _settings(raw["esmda"], path.parent),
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
