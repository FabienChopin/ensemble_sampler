"""Read the configuration files: the inversion YAML and calcul.yaml.

Error messages say where the problem is. YAML keys and messages are in
French: they are the user interface.
"""

import math
import os
import re
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import yaml

from .data import Observations, Series, load_series
from .prior import (
    DISTRIBUTIONS,
    KERNELS,
    Z95,
    Parameter,
    Prior,
    load_reference,
    read_table,
)

CALCUL_FILE = "calcul.yaml"


class ConfigError(ValueError):
    """Error in a configuration file."""


# ---------------- helpers ----------------


class _Loader(yaml.SafeLoader):
    """Safe YAML that also reads 1e6 and 1.0e6 as numbers.

    YAML 1.1 alone requires 1.0e+6.
    """


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:[0-9][0-9_]*)?(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789."),
)


def _yaml(path):
    try:
        raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    except FileNotFoundError:
        raise ConfigError(f"Fichier « {path} » introuvable.") from None
    except UnicodeDecodeError:
        raise ConfigError(
            f"Le fichier « {path} » n'est pas encodé en UTF-8."
        ) from None
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"Impossible de lire « {path} » :\n{e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Le fichier « {path} » est vide ou mal structuré.")
    return raw


def _keys(where, d, *required, optional=()):
    if not isinstance(d, dict):
        raise ConfigError(
            f"{where} : une liste de clés « nom: valeur » est attendue."
        )
    allowed = required + tuple(optional)
    for k in d:
        if k not in allowed:
            hint = get_close_matches(str(k), allowed, n=1)
            hint = (
                f"Vouliez-vous dire « {hint[0]} » ?"
                if hint
                else f"Clés possibles : {', '.join(allowed)}."
            )
            raise ConfigError(f"{where} : clé « {k} » inconnue. {hint}")
    for k in required:
        if k not in d:
            raise ConfigError(f"{where} : la clé « {k} » est obligatoire.")


def _number(where, value, positive=False, integer=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ConfigError(
            f"{where} : un nombre est attendu (reçu « {value} »)."
        )
    if integer and int(value) != value:
        raise ConfigError(
            f"{where} : un nombre entier est attendu (reçu {value})."
        )
    if positive and not value > 0:
        raise ConfigError(
            f"{where} : doit être strictement positif (reçu {value})."
        )
    return int(value) if integer else float(value)


def _path(base_dir, value, where):
    """Return a path relative to the YAML; ~ and $VAR are expanded."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"{where} : un chemin est attendu (reçu « {value} »)."
        )
    for name in re.findall(r"\$\{?(\w+)", value):
        if name not in os.environ:
            raise ConfigError(
                f"{where} : la variable d'environnement ${name} "
                f"n'est pas définie."
            )
    return base_dir / os.path.expanduser(os.path.expandvars(value.strip()))


def _file(base_dir, value, where):
    path = _path(base_dir, value, where)
    if not path.is_file():
        raise ConfigError(f"{where} : fichier « {path} » introuvable.")
    return path


# ---------------- sections ----------------


def _abscissas(a):
    if not isinstance(a, dict):
        raise ConfigError(
            "abscisses : une liste « nom: {debut, fin, points} » "
            "est attendue."
        )
    out = {}
    for name, g in a.items():
        where = f"abscisses > {name}"
        _keys(where, g, "debut", "fin", "points")
        lo = _number(f"{where} > debut", g["debut"])
        hi = _number(f"{where} > fin", g["fin"])
        n = _number(
            f"{where} > points", g["points"], positive=True, integer=True
        )
        if hi <= lo or n < 2:
            raise ConfigError(
                f"{where} : fin doit dépasser debut, et il faut au moins "
                f"2 points."
            )
        out[str(name)] = np.linspace(lo, hi, n)
    return out


def _band(where, b, grid, base_dir, distribution):
    """Return the (low, high) band of a parameter.

    Accepted forms of « bande »:
        {entre: [a, b]}
        {reference: file, pourcent: x}
        {reference: file, ecart: x}
        {moyenne: μ, ecart_type: σ}  (normale only: [μ - Z95 σ, μ + Z95 σ])
    """
    if (
        isinstance(b, dict)
        and "entre" not in b
        and ("moyenne" in b or "ecart_type" in b)
    ):
        _keys(where, b, "moyenne", "ecart_type")
        if distribution != "normale":
            raise ConfigError(
                f"{where} : moyenne / ecart_type n'est accepté que pour la "
                f"loi normale ; pour la loi {distribution}, écrivez "
                f"bande: {{entre: [bas, haut]}}."
            )
        mu = _number(f"{where} > moyenne", b["moyenne"])
        sd = _number(f"{where} > ecart_type", b["ecart_type"], positive=True)
        return mu - Z95 * sd, mu + Z95 * sd
    if isinstance(b, dict) and "entre" in b:
        _keys(where, b, "entre")
        if not isinstance(b["entre"], list) or len(b["entre"]) != 2:
            raise ConfigError(
                f"{where} > entre : deux nombres [bas, haut] sont attendus."
            )
        return [_number(f"{where} > entre", v) for v in b["entre"]]
    kind = "pourcent" if isinstance(b, dict) and "pourcent" in b else "ecart"
    _keys(where, b, "reference", kind)
    if grid is None:
        raise ConfigError(
            f"{where} : une référence n'a de sens que pour une courbe ; "
            f"pour un scalaire, écrivez bande: {{entre: [bas, haut]}}."
        )
    ref = load_reference(
        _file(base_dir, b["reference"], f"{where} > reference"), grid
    )
    v = _number(f"{where} > {kind}", b[kind], positive=True)
    if kind == "pourcent":
        return ref * (1 - v / 100), ref * (1 + v / 100)
    return ref - v, ref + v


def _name(where, name):
    """Check a parameter or series name: no space, no dot.

    « nom.abscisse » is reserved for the abscissa of a curve.
    """
    if (
        not isinstance(name, str)
        or not name
        or any(ch.isspace() or ch == "." for ch in name)
    ):
        raise ConfigError(
            f"{where} : un nom sans espace ni point est attendu "
            f"(reçu « {name} »)."
        )


def _choice(where, value, choices, adjective="inconnu"):
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(
            f"{where} : « {value} » {adjective}. Choix possibles : "
            f"{', '.join(choices) or 'aucun'}."
        )


def _parameter(name, p, abscissas, base_dir):
    where = f"parametres > {name}"
    _name(where, name)
    curve = isinstance(p, dict) and "abscisse" in p
    if curve:
        keys = ("abscisse", "loi", "bande", "noyau", "longueur_correlation")
    else:
        keys = ("loi", "bande")
    _keys(where, p, *keys)
    _choice(f"{where} > loi", p["loi"], DISTRIBUTIONS, "inconnue")
    grid = kernel = ell = None
    if curve:
        _choice(f"{where} > abscisse", p["abscisse"], abscissas, "inconnue")
        _choice(f"{where} > noyau", p["noyau"], KERNELS)
        grid, kernel = abscissas[p["abscisse"]], p["noyau"]
        ell = _number(
            f"{where} > longueur_correlation",
            p["longueur_correlation"],
            positive=True,
        )
    try:
        lo, hi = _band(
            f"{where} > bande", p["bande"], grid, base_dir, p["loi"]
        )
        return Parameter(
            name, p["loi"], lo, hi, grid, kernel, ell, p.get("abscisse", "")
        )
    except ValueError as e:
        raise ConfigError(str(e)) from None


def _fixed(name, p, base_dir):
    """Read a fixed parameter: « valeur » instead of « loi », « bande ».

    Returns:
        {"nom": value, "nom.abscisse": abscissa}, as for one member: a
        number (scalar), a list or a 1-column file (array without abscissa),
        a 2-column file (curve: abscissa, value).
    """
    where = f"parametres > {name}"
    if len(p) > 1:
        others = ", ".join(f"« {k} »" for k in p if k != "valeur")
        raise ConfigError(
            f"{where} : « valeur » (paramètre fixé) va seule ; retirez "
            f"{others}, ou retirez « valeur » pour estimer le paramètre."
        )
    v, where = p["valeur"], f"{where} > valeur"
    if isinstance(v, list):
        if not v:
            raise ConfigError(f"{where} : liste vide.")
        return {name: np.array([_number(where, x) for x in v])}
    if not isinstance(v, str):
        return {name: _number(where, v)}
    path = _file(base_dir, v, where)
    try:
        data = read_table(path, f"{where} : fichier {path}")
    except ValueError as e:
        raise ConfigError(str(e)) from None
    if data.shape[1] == 1:
        return {name: data[:, 0]}
    if data.shape[1] != 2:
        raise ConfigError(
            f"{where} : fichier {path} : 1 colonne (valeurs) ou 2 colonnes "
            f"(abscisse, valeur) attendues, {data.shape[1]} trouvées."
        )
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ConfigError(
            f"{where} : fichier {path} : les abscisses doivent être "
            f"strictement croissantes."
        )
    return {name: data[:, 1], f"{name}.abscisse": data[:, 0]}


def _prior(raw, base_dir):
    abscissas = _abscissas(raw.get("abscisses", {}))
    params = raw["parametres"]
    if not isinstance(params, dict) or not params:
        raise ConfigError("parametres : au moins un paramètre est attendu.")
    inverted, fixed = [], {}
    for name, p in params.items():
        if isinstance(p, dict) and "valeur" in p:
            _name(f"parametres > {name}", name)
            fixed.update(_fixed(str(name), p, base_dir))
        else:
            inverted.append(_parameter(str(name), p, abscissas, base_dir))
    if not inverted:
        raise ConfigError(
            "parametres : tous les paramètres sont fixés (« valeur ») ; il "
            "en faut au moins un à estimer."
        )
    return Prior(inverted, fixed)


def _sigma(where, d):
    """Return the sigma of a series; None if read from the data file."""
    sigma = d["sigma"]
    if sigma == "derniere_colonne" and "mesures" in d:
        return None
    if isinstance(sigma, str):
        if "mesures" in d:
            raise ConfigError(
                f"{where} > sigma : « {sigma} » non reconnu. Valeurs "
                f"acceptées : un nombre (même sigma pour toute la série) ou "
                f"« derniere_colonne » (sigma de chaque mesure, en dernière "
                f"colonne du fichier de mesures)."
            )
        raise ConfigError(
            f"{where} > sigma : un nombre est attendu pour une mesure "
            f"scalaire (reçu « {sigma} »)."
        )
    return _number(f"{where} > sigma", sigma, positive=True)


def _observations(sorties, base_dir):
    if not isinstance(sorties, dict) or not sorties:
        raise ConfigError("sorties : au moins une série mesurée est attendue.")
    series = []
    for name, d in sorties.items():
        where = f"sorties > {name}"
        _name(where, name)
        _keys(where, d, "sigma", optional=("mesures", "valeur"))
        if ("mesures" in d) == ("valeur" in d):
            raise ConfigError(
                f"{where} : donnez soit « mesures » (fichier d'une courbe "
                f"mesurée), soit « valeur » (une mesure scalaire)."
            )
        sigma = _sigma(where, d)
        if "valeur" in d:
            value = _number(f"{where} > valeur", d["valeur"])
            series.append(Series(str(name), None, np.array([value]), sigma))
            continue
        path = _file(base_dir, d["mesures"], f"{where} > mesures")
        try:
            series.append(load_series(str(name), path, sigma))
        except ValueError as e:
            raise ConfigError(str(e)) from None
    return Observations(series)


def _settings(e, base_dir):
    _keys("esmda", e, "membres", "iterations", "graine", "dossier")
    ne = _number("esmda > membres", e["membres"], positive=True, integer=True)
    if ne < 2:
        raise ConfigError("esmda > membres : il faut au moins 2 membres.")
    seed = _number("esmda > graine", e["graine"], integer=True)
    if seed < 0:
        raise ConfigError(
            f"esmda > graine : un entier positif ou nul est attendu "
            f"(reçu {seed})."
        )
    return {
        "membres": ne,
        "iterations": _number(
            "esmda > iterations", e["iterations"], positive=True, integer=True
        ),
        "graine": seed,
        "dossier": _path(base_dir, e["dossier"], "esmda > dossier").resolve(),
    }


# ---------------- entry points ----------------


def load_prior(path):
    """Read only the abscissas and parameters (no measurements).

    Used to generate synthetic data.

    Args:
        path: The inversion YAML.

    Returns:
        The Prior.
    """
    path = Path(path)
    raw = _yaml(path)
    if "parametres" not in raw:
        raise ConfigError(f"Section « parametres » manquante dans « {path} ».")
    return _prior(raw, path.parent)


def load_config(path):
    """Read the inversion YAML.

    Args:
        path: The inversion YAML.

    Returns:
        A dict with keys "prior", "sorties", "esmda" (settings), "path"
        (the YAML file) and "fingerprint" (text that determines the results:
        YAML without comments, then the files it reads).
    """
    path = Path(path)
    raw = _yaml(path)
    _keys(
        f"« {path} »",
        raw,
        "parametres",
        "sorties",
        "esmda",
        optional=("abscisses",),
    )
    prior = _prior(raw, path.parent)
    obs = _observations(raw["sorties"], path.parent)
    files = []
    for p in raw["parametres"].values():
        if isinstance(p.get("valeur"), str):
            files.append(p["valeur"])
        elif "reference" in p.get("bande", {}):
            files.append(p["bande"]["reference"])
    files += [d["mesures"] for d in raw["sorties"].values() if "mesures" in d]
    fingerprint = yaml.safe_dump(
        raw, sort_keys=False, allow_unicode=True
    ) + "".join(
        f"\n--- {f}\n"
        + _path(path.parent, f, f).read_text(
            encoding="utf-8", errors="replace"
        )
        for f in files
    )
    return {
        "prior": prior,
        "sorties": obs,
        "esmda": _settings(raw["esmda"], path.parent),
        "path": path.resolve(),
        "fingerprint": fingerprint,
    }


def load_calcul(path):
    """Read calcul.yaml: the shell commands that run the code for an ensemble.

    Args:
        path: The calcul.yaml file.

    Returns:
        A dict with keys "commandes" (list of shell commands) and "path".
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(
            f"Fichier « {path} » introuvable. Il dit à esmda comment lancer "
            f"le code de calcul (voir exemple/calcul.yaml)."
        )
    raw = _yaml(path)
    _keys(path.name, raw, "commandes")
    cmds = raw["commandes"]
    cmds = [cmds] if isinstance(cmds, str) else cmds
    if (
        not isinstance(cmds, list)
        or not cmds
        or not all(isinstance(c, str) and c.strip() for c in cmds)
    ):
        raise ConfigError(
            f"{path.name} > commandes : une liste de commandes shell non "
            f"vides est attendue."
        )
    return {"commandes": cmds, "path": path.resolve()}
