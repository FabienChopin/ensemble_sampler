"""Enchaînement d'une inversion ES-MDA : `esmda run` (étapes internes : init, update).

esmda ne sait pas faire tourner le code de calcul : il exécute les commandes du fichier
calcul.yaml (écrit une fois par qui installe le code). Par itération, esmda ne connaît que
deux fichiers :

    iteration_k/x_current.npy   écrit par esmda : paramètres (Ne, Nx), une ligne par membre
    iteration_k/TC.npy          écrit par les commandes : sorties (Ne, N capteurs, points de temps)

Organisation du dossier de travail (clé « esmda > dossier ») :

    dossier/
      config.yaml          copie de la configuration utilisée
      etat.json            avancement
      positions.txt        positions des capteurs, une par ligne (ordre de TC.npy)
      parametres.txt       place de chaque paramètre dans une ligne de x_current.npy
      iteration_0/         prior
        u.npy              paramètres en espace log (ce que met à jour ES-MDA)
        x_current.npy      paramètres physiques (Ne, Nx)
        TC.npy             sorties du code
        G.npy              sorties aux instants de mesure (Ne, Nd)
      iteration_1/ …
      iteration_Na/        posterior

Boucle de `esmda run` :

    init : tire le prior dans iteration_0/x_current.npy
    pour k = 0 … Na :
        commandes de calcul.yaml : iteration_k/x_current.npy -> iteration_k/TC.npy
        update k : k < Na, écrit iteration_{k+1}/x_current.npy ; k = Na, posterior

Chaque étape déjà faite est reconnue et sautée : relancer `esmda run` après une
interruption reprend là où l'inversion s'était arrêtée, avec les mêmes résultats.
Un seul `esmda run` à la fois par dossier (ce n'est pas vérifié).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .core import esmda_update
from .prior import Prior

STATE_FILE = "etat.json"


class RunError(RuntimeError):
    """Erreur dans l'enchaînement des étapes."""


def _say(msg):
    print(msg, flush=True)


def _rng(seed, step):
    """Générateur aléatoire propre à chaque étape : reproductible même après une reprise."""
    return np.random.default_rng([seed, step])


def _save(path, array):
    """Écriture atomique : un fichier .npy n'existe que s'il est complet."""
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def _fingerprint(cfg):
    """Empreinte de ce qui détermine les résultats : contenu du YAML (hors commentaires) et
    fichiers de référence et de mesures."""
    # ordre des clés conservé : l'ordre des paramètres et des séries fixe les colonnes des fichiers
    h = hashlib.sha256(json.dumps(_plain(cfg["brut"]), ensure_ascii=False).encode())
    for f in cfg["fichiers"][1:]:                  # [0] = le YAML, déjà pris en compte ci-dessus
        h.update(Path(f).name.encode())
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def _plain(obj):
    """Copie JSON-compatible du YAML : clés en chaînes (une clé peut être un nombre ou une date)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def iteration_dir(root, k):
    return Path(root) / f"iteration_{k}"


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------- état ----------------

def _write_state(root, state):
    tmp = Path(root) / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(Path(root) / STATE_FILE)


def _read_state(root):
    return json.loads((Path(root) / STATE_FILE).read_text(encoding="utf-8"))


def _check_same_config(cfg, state):
    root = cfg["esmda"]["dossier"]
    if state["empreinte_configuration"] != _fingerprint(cfg):
        raise RunError(
            f"La configuration (YAML, fichiers de référence ou de mesures) a changé depuis le "
            f"début de l'inversion dans « {root} ».\n"
            f"Pour continuer cette inversion, remettez les fichiers d'origine (une copie du YAML "
            f"est dans {root / 'config.yaml'}).\n"
            f"Pour une nouvelle inversion, changez « esmda > dossier »."
        )


def _load_state(cfg):
    root = cfg["esmda"]["dossier"]
    if not (root / STATE_FILE).exists():
        raise RunError(f"Aucune inversion dans « {root} ». Lancez d'abord `esmda run` avec cette configuration.")
    state = _read_state(root)
    _check_same_config(cfg, state)
    return state


# ---------------- init : prior ----------------

INIT_FILES = {"config.yaml", "positions.txt", "parametres.txt", "iteration_0", STATE_FILE + ".tmp"}


def _only_initialisation_leftovers(root):
    """Vrai si le dossier est vide ou ne contient que les restes d'une initialisation interrompue."""
    names = {p.name for p in root.iterdir()}
    if not names <= INIT_FILES:
        return False
    d0 = root / "iteration_0"
    return not d0.exists() or {p.name for p in d0.iterdir()} <= {"u.npy", "x_current.npy", "u.tmp.npy", "x_current.tmp.npy"}


def init(cfg):
    """Crée le dossier de travail et tire le prior dans iteration_0/x_current.npy.
    Si l'inversion existe déjà (même configuration), ne fait rien."""
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["donnees"]
    root = s["dossier"]
    if cfg["chemin"].is_relative_to(root):
        raise RunError(
            f"Le dossier de travail « {root} » contient le fichier de configuration. "
            f"Choisissez pour « esmda > dossier » un sous-dossier dédié, par exemple « resultats »."
        )
    if root.exists() and not root.is_dir():
        raise RunError(f"« esmda > dossier » désigne un fichier existant : « {root} ». Un dossier est attendu.")
    if (root / STATE_FILE).exists():
        state = _load_state(cfg)
        _say(f"Inversion déjà initialisée dans {root} : rien à faire "
             f"({state['iterations_terminees']}/{s['iterations']} itérations faites).")
        return state
    if root.exists() and not _only_initialisation_leftovers(root):
        raise RunError(
            f"Le dossier « {root} » existe déjà et n'est pas vide, mais ne contient pas d'inversion "
            f"ES-MDA. Choisissez un autre « esmda > dossier »."
        )

    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg["chemin"], root / "config.yaml")
    obs.write_positions(root / "positions.txt")
    prior.write_layout(root / "parametres.txt")
    d0 = iteration_dir(root, 0)
    d0.mkdir(exist_ok=True)
    U = prior.sample_u(s["membres"], _rng(s["graine"], 0))
    _save(d0 / "u.npy", U)
    _save(d0 / "x_current.npy", Prior.to_physical(U))
    state = {
        "empreinte_configuration": _fingerprint(cfg),
        "membres": s["membres"], "iterations": s["iterations"], "graine": s["graine"],
        "Nx": prior.size, "Nd": obs.size,
        "iterations_terminees": 0,
        "posterior_simule": False,
        "historique": [f"{_now()} : initialisation, prior tiré ({s['membres']} membres)"],
    }
    _write_state(root, state)
    _say(f"Dossier de travail créé : {root}")
    _say(f"  prior : {s['membres']} membres × {prior.size} valeurs -> {d0 / 'x_current.npy'}")
    _say(f"  positions des capteurs (ordre de TC.npy) -> {root / 'positions.txt'}")
    _say(f"  place de chaque paramètre dans x_current.npy -> {root / 'parametres.txt'}")
    return state


# ---------------- update : mise à jour ES-MDA ----------------

def _misfit_report(obs, G):
    """Écart normalisé par sigma, moyen sur les membres, pour chaque série."""
    lines = []
    for srs in obs.series:
        sl = obs.slices[srs.name]
        r = (G[:, sl] - srs.values) / srs.sigma
        lines.append(f"    {srs.name:<24s} écart moyen = {np.sqrt((r**2).mean(1)).mean():8.2f} sigma")
    return "\n".join(lines)


def _read_G(obs, folder, ne):
    """Lit TC.npy et construit G. Un TC.npy invalide est renommé TC.invalide.npy (gardé pour
    examen) : TC.npy étant absent, votre script refera les calculs de cette itération."""
    path = folder / "TC.npy"
    if not path.exists():
        raise RunError(
            f"{path} est absent.\n"
            f"Les commandes de calcul.yaml doivent lire {folder / 'x_current.npy'} et écrire "
            f"TC.npy dans ce dossier."
        )
    try:
        try:
            tc = np.load(path)
        except Exception as e:                   # fichier tronqué, corrompu, illisible…
            raise ValueError(
                f"impossible de lire TC.npy ({type(e).__name__} : {e}) ; "
                f"fichier probablement incomplet (écriture interrompue)"
            ) from None
        return obs.build_G_from_tc(tc, n_members=ne)
    except ValueError as e:
        bad = folder / "TC.invalide.npy"
        path.replace(bad)
        raise RunError(
            f"{folder.name} : {e}\n"
            f"Le fichier a été renommé {bad} pour examen. Corrigez la cause puis relancez "
            f"`esmda run` : les calculs de cette itération seront refaits."
        ) from None


def update(cfg, k=None):
    """Assimile les sorties de l'itération k (iteration_k/TC.npy).

    k < Na : mise à jour ES-MDA, écrit iteration_{k+1}/x_current.npy ;
    k = Na : posterior, mesure seulement l'ajustement final.
    k omis : la prochaine itération à assimiler. Une itération déjà assimilée est sautée.
    Renvoie le dossier de la prochaine itération à calculer, ou None si l'inversion est finie."""
    s, obs = cfg["esmda"], cfg["donnees"]
    root, na, ne = s["dossier"], s["iterations"], s["membres"]
    state = _load_state(cfg)
    done = state["iterations_terminees"] + (1 if state["posterior_simule"] else 0)   # TC.npy déjà assimilés
    if k is None:
        k = done
    if not 0 <= k <= na:
        raise RunError(f"Itération {k} : les itérations vont de 0 à {na} (iterations = {na}, {na} = posterior).")
    if k < done:
        _say(f"Itération {k} déjà assimilée : rien à faire.")
        return iteration_dir(root, done) if done <= na else None
    if k > done:
        raise RunError(
            f"Itération {k} : l'itération {done} n'a pas encore été assimilée. "
            f"Assimilez d'abord l'itération {done}."
        )

    folder = iteration_dir(root, k)
    G = _read_G(obs, folder, ne)
    _save(folder / "G.npy", G)
    if k == na:
        _say(f"=== Posterior (itération {na}) ===")
        _say(_misfit_report(obs, G))
        state["posterior_simule"] = True
        state["historique"].append(f"{_now()} : posterior assimilé")
        _write_state(root, state)
        _say(f"Inversion terminée : {na}/{na} itérations, posterior simulé.")
        _say(f"  paramètres du posterior : {folder / 'x_current.npy'}")
        return None

    _say(f"=== Itération {k + 1}/{na} (alpha = {s['alphas'][k]:g}) ===")
    _say(_misfit_report(obs, G))
    U = np.load(folder / "u.npy")
    U_next = esmda_update(U, G, obs.d_obs, obs.r_var, s["alphas"][k], _rng(s["graine"], k + 1))
    nxt = iteration_dir(root, k + 1)
    nxt.mkdir(exist_ok=True)
    _save(nxt / "u.npy", U_next)
    _save(nxt / "x_current.npy", Prior.to_physical(U_next))
    state["iterations_terminees"] = k + 1
    state["historique"].append(f"{_now()} : itération {k + 1}/{na} terminée")
    _write_state(root, state)
    what = "posterior" if k + 1 == na else f"itération {k + 1}"
    _say(f"  mise à jour -> {nxt / 'x_current.npy'} ({what})")
    return nxt


# ---------------- esmda run ----------------

def compute(cfg, calcul, k):
    """Exécute les commandes de calcul.yaml pour l'itération k, si TC.npy n'existe pas déjà."""
    s = cfg["esmda"]
    root = s["dossier"]
    folder = iteration_dir(root, k)
    if (folder / "TC.npy").exists():
        _say(f"  TC.npy déjà présent dans {folder}, calcul non relancé.")
        return
    env = dict(
        os.environ,
        DOSSIER=str(folder), ITERATION=str(k),
        MEMBRES=str(s["membres"]), ITERATIONS=str(s["iterations"]),
        PARAMETRES=str(root / "parametres.txt"), POSITIONS=str(root / "positions.txt"),
        # python3 dans les commandes = celui qui exécute esmda (même environnement virtuel)
        PATH=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]),
    )
    for command in calcul["commandes"]:
        _say(f"  calcul : {command}")
        result = subprocess.run(["bash", "-c", command], cwd=calcul["chemin"].parent, env=env)
        if result.returncode != 0:
            raise RunError(
                f"Itération {k} : la commande de calcul a échoué (code de retour {result.returncode}).\n"
                f"Commande : {command}\n(dans {calcul['chemin']})\n"
                f"Corrigez le problème puis relancez `esmda run` : l'inversion reprendra à cette itération."
            )


def run(cfg, calcul):
    """Lance ou reprend l'inversion complète."""
    s = cfg["esmda"]
    na = s["iterations"]
    state = init(cfg)
    start = state["iterations_terminees"] + (1 if state["posterior_simule"] else 0)
    for k in range(start, na + 1):
        _say(f"\n--- Calcul de l'{'ensemble posterior' if k == na else f'itération {k}'} "
             f"({s['membres']} membres) ---")
        compute(cfg, calcul, k)
        update(cfg, k)
    return iteration_dir(s["dossier"], na)
