"""`esmda run` : l'enchaînement d'une inversion ES-MDA.

esmda ne sait pas faire tourner le code de calcul : il exécute les commandes de calcul.yaml.
Par itération k, il ne connaît que deux fichiers :

    iteration_k/entree_code.npy    écrit par esmda : exp(m), (Ne, Nm), une ligne par membre
    iteration_k/sorties_code.npy   écrit par les commandes : (Ne, N séries, points de la grille de temps)

Dossier de travail (« esmda > dossier ») :

    config.yaml      copie de la configuration
    empreinte.txt    empreinte de la configuration (reprise refusée si elle a changé)
    positions.txt    positions des capteurs, une par ligne (ordre de sorties_code.npy)
    parametres.txt   place de chaque paramètre dans une ligne de entree_code.npy
    iteration_k/     m.npy           paramètres m (en log), ce que met à jour ES-MDA
                     entree_code.npy exp(m) : ce que lit le code
                     sorties_code.npy
                     d.npy           données prédites d = g(m), aux instants de mesure
    iteration_Na/    posterior

Avancement : l'itération k est finie quand iteration_k/d.npy existe (écrit en dernier).
Tous les fichiers sont écrits de façon atomique, et chaque étape a son propre générateur
aléatoire : relancer `esmda run` reprend là où il s'était arrêté, avec les mêmes résultats.
Un seul `esmda run` à la fois par dossier (ce n'est pas vérifié).
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .core import esmda_update


class RunError(RuntimeError):
    pass


def iteration_dir(root, k):
    return Path(root) / f"iteration_{k}"


def _rng(seed, step):
    return np.random.default_rng([seed, step])


def _save(path, array):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def finished(cfg):
    """Nombre d'itérations finies (0 … Na + 1)."""
    root, k = cfg["esmda"]["dossier"], 0
    while (iteration_dir(root, k) / "d.npy").exists():
        k += 1
    return k


def init(cfg):
    """Prépare le dossier de travail et tire le prior. Sans effet si c'est déjà fait."""
    s, prior = cfg["esmda"], cfg["prior"]
    root = s["dossier"]
    stamp = root / "empreinte.txt"
    digest = hashlib.sha256(cfg["empreinte"].encode()).hexdigest()
    if cfg["chemin"].is_relative_to(root):
        raise RunError(f"Le dossier de travail « {root} » contient le fichier de configuration : "
                       f"choisissez un sous-dossier dédié, par exemple « resultats ».")
    if stamp.exists():
        if stamp.read_text().strip() != digest:
            raise RunError(
                f"La configuration (YAML, fichiers de référence ou de mesures) a changé depuis le début "
                f"de l'inversion dans « {root} ». Remettez les fichiers d'origine (copie du YAML dans "
                f"{root / 'config.yaml'}) ou changez « esmda > dossier » pour une nouvelle inversion."
            )
    elif root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise RunError(f"« {root} » existe déjà et n'est pas une inversion ES-MDA : changez « esmda > dossier ».")
    else:
        root.mkdir(parents=True, exist_ok=True)
        shutil.copy(cfg["chemin"], root / "config.yaml")
        cfg["donnees"].write_positions(root / "positions.txt")
        prior.write_layout(root / "parametres.txt")
        stamp.write_text(digest + "\n")
    dossier0 = iteration_dir(root, 0)
    if not (dossier0 / "entree_code.npy").exists():
        dossier0.mkdir(exist_ok=True)
        m = prior.sample_m(s["membres"], _rng(s["graine"], 0))
        _save(dossier0 / "m.npy", m)
        _save(dossier0 / "entree_code.npy", np.exp(m))
        print(f"Prior : {s['membres']} membres × {prior.size} valeurs -> {dossier0 / 'entree_code.npy'}")


def compute(cfg, calcul, k):
    """Exécute les commandes de calcul.yaml pour l'itération k, sauf si sorties_code.npy existe déjà."""
    s = cfg["esmda"]
    folder = iteration_dir(s["dossier"], k)
    if (folder / "sorties_code.npy").exists():
        print(f"  sorties_code.npy déjà présent dans {folder}, calcul non relancé.")
        return
    env = dict(os.environ, DOSSIER=str(folder), ITERATION=str(k), MEMBRES=str(s["membres"]),
               ITERATIONS=str(s["iterations"]), PARAMETRES=str(s["dossier"] / "parametres.txt"),
               POSITIONS=str(s["dossier"] / "positions.txt"),
               PATH=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    for command in calcul["commandes"]:
        print(f"  calcul : {command}", flush=True)
        code = subprocess.run(["bash", "-c", command], cwd=calcul["chemin"].parent, env=env).returncode
        if code != 0:
            raise RunError(f"Itération {k} : la commande de calcul a échoué (code de retour {code}).\n"
                           f"Commande : {command}\nCorrigez puis relancez `esmda run` : "
                           f"l'inversion reprendra à cette itération.")


def update(cfg, k):
    """Lit sorties_code.npy de l'itération k ; si k < Na, écrit l'itération k + 1 ; marque k comme finie."""
    s, obs = cfg["esmda"], cfg["donnees"]
    na, folder = s["iterations"], iteration_dir(s["dossier"], k)
    out_path = folder / "sorties_code.npy"
    if not out_path.exists():
        raise RunError(f"{out_path} est absent : les commandes de calcul.yaml doivent l'écrire.")
    try:
        d = obs.d_from_sorties(np.load(out_path), s["membres"])
    except (ValueError, OSError, EOFError) as e:     # forme fausse, NaN, fichier tronqué…
        out_path.replace(folder / "sorties_code.invalide.npy")
        raise RunError(f"Itération {k} : {e}\nFichier renommé sorties_code.invalide.npy pour examen. Corrigez puis "
                       f"relancez `esmda run` : les calculs de cette itération seront refaits.") from None
    print(f"=== {'Posterior' if k == na else f'Itération {k + 1}/{na}'} : écart moyen aux mesures ===")
    for name, m in obs.misfit(d).items():
        print(f"    {name:<24s} {m:8.2f} sigma")
    if k < na:
        m = esmda_update(np.load(folder / "m.npy"), d, obs.d_obs, obs.C_D, na, _rng(s["graine"], k + 1))
        nxt = iteration_dir(s["dossier"], k + 1)
        nxt.mkdir(exist_ok=True)
        _save(nxt / "m.npy", m)
        _save(nxt / "entree_code.npy", np.exp(m))
    _save(folder / "d.npy", d)                       # en dernier : l'itération k est finie


def run(cfg, calcul):
    """Lance ou reprend l'inversion : Na mises à jour (α = Na à chaque fois), puis le posterior."""
    na = cfg["esmda"]["iterations"]
    init(cfg)
    for k in range(finished(cfg), na + 1):
        print(f"\n--- Calcul de l'{'ensemble posterior' if k == na else f'itération {k}'} ---", flush=True)
        compute(cfg, calcul, k)
        update(cfg, k)
    print(f"\nInversion terminée : {na} itérations, posterior dans {iteration_dir(cfg['esmda']['dossier'], na)}")
