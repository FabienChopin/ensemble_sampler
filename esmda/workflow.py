"""Enchaînement complet d'une inversion ES-MDA : `esmda run`.

Organisation du dossier de travail (clé « esmda > dossier ») :

    dossier/
      config.yaml          copie de la configuration utilisée
      etat.json            avancement (pour la reprise après interruption)
      positions.txt        positions des capteurs, pour l'extracteur
      parametres.txt       place de chaque paramètre dans une ligne de x_current.npy
      iteration_0/         prior
        u.npy              paramètres en espace log (ce que met à jour ES-MDA)
        x_current.npy      paramètres physiques (Ne, Nx), lus par la transformation d'entrée
        TC.npy             sorties simulées (Ne, N capteurs, instants), écrites par l'extracteur
        G.npy              sorties simulées aux instants de mesure (Ne, Nd)
      iteration_1/ …
      iteration_Na/        posterior (u.npy, x_current.npy, et TC.npy, G.npy : le posterior
                           est simulé pour mesurer l'ajustement final)

Reprise : relancer `esmda run` reprend à la dernière étape terminée. Une étape n'est
considérée terminée qu'une fois ses fichiers entièrement écrits.

Un seul `esmda run` à la fois par dossier : ce n'est pas vérifié (pas de verrou).
"""
import hashlib
import json
import re
import shlex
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
    """Erreur pendant l'enchaînement des itérations."""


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
    """Empreinte de ce qui détermine les résultats : contenu du YAML (hors commentaires et hors
    « esmda > simulation », que l'on peut corriger en cours de route) et fichiers de référence
    et de mesures."""
    raw = _plain(cfg["brut"])
    if isinstance(raw.get("esmda"), dict):
        raw["esmda"].pop("simulation", None)
    # ordre des clés conservé : l'ordre des paramètres et des séries fixe les colonnes des fichiers
    h = hashlib.sha256(json.dumps(raw, ensure_ascii=False).encode())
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


# ---------------- état ----------------

def _write_state(root, state):
    tmp = Path(root) / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(Path(root) / STATE_FILE)


def _read_state(root):
    return json.loads((Path(root) / STATE_FILE).read_text(encoding="utf-8"))


def _initialise(cfg):
    """Crée le dossier de travail et tire le prior (itération 0)."""
    s, root = cfg["esmda"], cfg["esmda"]["dossier"]
    prior, obs = cfg["prior"], cfg["donnees"]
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
    _say(f"  prior tiré : {s['membres']} membres × {prior.size} valeurs -> {d0 / 'x_current.npy'}")
    _say(f"  positions des capteurs -> {root / 'positions.txt'}")
    _say(f"  découpage de x_current.npy par paramètre -> {root / 'parametres.txt'}")
    return state


def _check_resume(cfg, state):
    s = cfg["esmda"]
    if state["empreinte_configuration"] != _fingerprint(cfg):
        raise RunError(
            f"La configuration (YAML, fichiers de référence ou de mesures) a changé depuis le "
            f"lancement de cette inversion dans « {s['dossier']} ».\n"
            f"Seule la commande « esmda > simulation » peut être modifiée en cours d'inversion.\n"
            f"Pour continuer cette inversion, remettez les fichiers d'origine (une copie du YAML "
            f"est dans {s['dossier'] / 'config.yaml'}).\n"
            f"Pour une nouvelle inversion, changez « esmda > dossier »."
        )


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------- simulation ----------------

def _simulate(cfg, k):
    """Lance la commande de l'utilisateur pour l'itération k et attend TC.npy."""
    s = cfg["esmda"]
    folder = iteration_dir(s["dossier"], k)
    tc = folder / "TC.npy"
    if tc.exists():
        _say(f"  TC.npy déjà présent dans {folder}, simulation non relancée.")
        return
    marker = folder / "simulation_lancee.txt"
    if marker.exists():
        _say(f"  Attention : une simulation de l'itération {k} avait été lancée "
             f"({marker.read_text(encoding='utf-8').strip()}) sans produire TC.npy. Elle est relancée.\n"
             f"  Si des calculs de cette simulation tournent encore, annulez-les avant : "
             f"sinon deux simulations écriront dans le même dossier.")
    marker.write_text(_now() + "\n", encoding="utf-8")
    # remplacement simple (pas str.format) : la commande peut contenir des accolades shell, ex. ${VAR}
    # chemins protégés (shlex.quote) : espaces et caractères spéciaux possibles
    values = {"dossier": shlex.quote(str(folder)), "iteration": str(k), "python": shlex.quote(sys.executable)}
    command = re.sub(r"\{(dossier|iteration|python)\}", lambda m: values[m.group(1)], s["simulation"])
    _say(f"  simulation : {command}")
    result = subprocess.run(command, shell=True, cwd=cfg["chemin"].parent)
    if result.returncode != 0:
        raise RunError(
            f"La commande de simulation de l'itération {k} a échoué (code de retour {result.returncode}).\n"
            f"Commande : {command}\nCorrigez le problème puis relancez `esmda run` : "
            f"l'inversion reprendra à cette itération."
        )
    if not tc.exists():
        raise RunError(
            f"La commande de simulation de l'itération {k} s'est terminée sans erreur, "
            f"mais {tc} est absent. L'extracteur doit écrire TC.npy dans le dossier de l'itération."
        )


def _misfit_report(obs, G):
    """Écart normalisé par sigma, moyen sur les membres, pour chaque série."""
    lines = []
    for srs in obs.series:
        sl = obs.slices[srs.name]
        r = (G[:, sl] - srs.values) / srs.sigma
        lines.append(f"    {srs.name:<24s} écart moyen = {np.sqrt((r**2).mean(1)).mean():8.2f} sigma")
    return "\n".join(lines)


def _read_G(obs, folder, ne, label):
    """Lit TC.npy et construit G. Un TC.npy invalide est renommé TC.invalide.npy (gardé pour
    examen) : à la relance de `esmda run`, la simulation de cette itération est refaite."""
    path = folder / "TC.npy"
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
        (folder / "simulation_lancee.txt").unlink(missing_ok=True)   # simulation terminée, pas interrompue
        raise RunError(
            f"{label} : {e}\n"
            f"Le fichier a été renommé {bad} pour examen. Corrigez la cause puis relancez "
            f"`esmda run` : la commande de simulation de cette itération sera relancée "
            f"(si elle réutilise des résultats intermédiaires, supprimez-les d'abord)."
        ) from None


INIT_FILES = {"config.yaml", "positions.txt", "iteration_0", STATE_FILE + ".tmp"}


def _only_initialisation_leftovers(root):
    """Vrai si le dossier est vide ou ne contient que les restes d'une initialisation interrompue."""
    names = {p.name for p in root.iterdir()}
    if not names <= INIT_FILES:
        return False
    d0 = root / "iteration_0"
    return not d0.exists() or {p.name for p in d0.iterdir()} <= {"u.npy", "x_current.npy", "u.tmp.npy", "x_current.tmp.npy"}


# ---------------- boucle principale ----------------

def run(cfg):
    """Lance ou reprend l'inversion. Un seul `esmda run` à la fois par dossier (non vérifié)."""
    root = cfg["esmda"]["dossier"]
    if cfg["chemin"].is_relative_to(root):
        raise RunError(
            f"Le dossier de travail « {root} » contient le fichier de configuration. "
            f"Choisissez pour « esmda > dossier » un sous-dossier dédié, par exemple « resultats »."
        )
    if root.exists() and not root.is_dir():
        raise RunError(f"« esmda > dossier » désigne un fichier existant : « {root} ». Un dossier est attendu.")
    if root.exists() and not (root / STATE_FILE).exists() and not _only_initialisation_leftovers(root):
        raise RunError(
            f"Le dossier « {root} » existe déjà et n'est pas vide, mais ne contient pas d'inversion "
            f"ES-MDA. Choisissez un autre « esmda > dossier »."
        )
    return _run(cfg)


def _run(cfg):
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["donnees"]
    root, na, ne = s["dossier"], s["iterations"], s["membres"]

    if (root / STATE_FILE).exists():
        state = _read_state(root)
        _check_resume(cfg, state)
        _say(f"Reprise de l'inversion dans {root} : {state['iterations_terminees']}/{na} itérations terminées.")
    else:
        state = _initialise(cfg)

    for k in range(state["iterations_terminees"], na):
        _say(f"\n=== Itération {k + 1}/{na} (alpha = {s['alphas'][k]:g}) ===")
        folder = iteration_dir(root, k)
        _simulate(cfg, k)
        G = _read_G(obs, folder, ne, f"Itération {k}")
        _save(folder / "G.npy", G)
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
        _say(f"  mise à jour terminée -> {nxt / 'x_current.npy'}")

    post = iteration_dir(root, na)
    if not state.get("posterior_simule", False):
        _say("\n=== Simulation du posterior (ajustement final) ===")
        _simulate(cfg, na)
        G = _read_G(obs, post, ne, f"Posterior (itération {na})")
        _save(post / "G.npy", G)
        _say(_misfit_report(obs, G))
        state["posterior_simule"] = True
        state["historique"].append(f"{_now()} : posterior simulé")
        _write_state(root, state)

    _say(f"\nInversion terminée : {na}/{na} itérations, posterior simulé.")
    _say(f"  paramètres du posterior : {post / 'x_current.npy'}")
    _say(f"  sorties simulées du posterior : {post / 'TC.npy'}")
    return post
