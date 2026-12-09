"""`esmda run` : l'enchaînement d'une inversion ES-MDA.

esmda ne sait pas faire tourner le code de calcul : il exécute les commandes de calcul.yaml.
Entre esmda et le code, il n'y a que deux fichiers par itération k, dont le contenu est
désigné par des noms (ceux du YAML) :

    iteration_k/parametres.npz   écrit par esmda, lu par les commandes
        « nom »            valeurs du paramètre, (Ne,) pour un scalaire, (Ne, n) pour une courbe
        « nom.abscisse »   (n,) : abscisse d'une courbe
    iteration_k/sorties.npz      écrit par les commandes, lu par esmda
        « nom »            courbe calculée pour la série mesurée « nom », (Ne, n),
                           ou (Ne,) pour une mesure scalaire (« valeur » dans le YAML)
        « nom.abscisse »   (n,) : abscisses où le code l'a calculée (pas pour une mesure scalaire)

Dossier de travail (« esmda > dossier ») :

    config.yaml      copie de la configuration
    empreinte.txt    empreinte de la configuration (reprise refusée si elle a changé)
    iteration_k/     m.npy            paramètres m (Ne, Nm), gaussiens : ce que met à jour ES-MDA
                     parametres.npz   valeurs physiques, par nom
                     sorties.npz
                     d.npy            données prédites d = g(m), aux abscisses de mesure (Ne, Nd)
    iteration_Na/    posterior

Avancement : l'itération k est finie quand iteration_k/d.npy existe (écrit en dernier). Chaque
étape a son propre générateur aléatoire : relancer `esmda run` reprend là où il s'était
arrêté, avec les mêmes résultats. Un seul `esmda run` à la fois par dossier (non vérifié).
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


def _save(path, write):
    """Écrit le fichier d'un coup : s'il existe, il est complet."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    tmp.replace(path)


def _save_parameters(prior, folder, m):
    _save(folder / "m.npy", lambda f: np.save(f, m))
    _save(folder / "parametres.npz", lambda f: np.savez(f, **prior.to_physical(m)))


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
        stamp.write_text(digest + "\n")
    dossier0 = iteration_dir(root, 0)
    if not (dossier0 / "parametres.npz").exists():
        dossier0.mkdir(exist_ok=True)
        _save_parameters(prior, dossier0, prior.sample_m(s["membres"], _rng(s["graine"], 0)))
        print(f"Prior : {s['membres']} membres -> {dossier0 / 'parametres.npz'}")


def compute(cfg, calcul, k):
    """Exécute les commandes de calcul.yaml pour l'itération k, sauf si sorties.npz existe déjà."""
    s = cfg["esmda"]
    folder = iteration_dir(s["dossier"], k)
    if (folder / "sorties.npz").exists():
        print(f"  sorties.npz déjà présent dans {folder}, calcul non relancé.")
        return
    env = dict(os.environ, DOSSIER=str(folder), ITERATION=str(k), MEMBRES=str(s["membres"]),
               ITERATIONS=str(s["iterations"]),
               PATH=os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]))
    for command in calcul["commandes"]:
        print(f"  calcul : {command}", flush=True)
        code = subprocess.run(["bash", "-c", command], cwd=calcul["chemin"].parent, env=env).returncode
        if code != 0:
            raise RunError(f"Itération {k} : la commande de calcul a échoué (code de retour {code}).\n"
                           f"Commande : {command}\nCorrigez puis relancez `esmda run` : "
                           f"l'inversion reprendra à cette itération.")


def update(cfg, k):
    """Lit sorties.npz de l'itération k ; si k < Na, écrit l'itération k + 1 ; marque k comme finie."""
    s, obs = cfg["esmda"], cfg["sorties"]
    na, folder = s["iterations"], iteration_dir(s["dossier"], k)
    out_path = folder / "sorties.npz"
    if not out_path.exists():
        raise RunError(f"{out_path} est absent : les commandes de calcul.yaml doivent l'écrire.")
    try:
        with np.load(out_path) as sorties:
            d = obs.d_from_sorties(sorties, s["membres"])
    except Exception as e:                           # nom ou forme faux, NaN, fichier tronqué…
        out_path.replace(folder / "sorties.invalide.npz")
        raise RunError(f"Itération {k} : {e}\nFichier renommé sorties.invalide.npz pour examen. Corrigez puis "
                       f"relancez `esmda run` : les calculs de cette itération seront refaits.") from None
    print(f"=== {'Posterior' if k == na else f'Itération {k + 1}/{na}'} : écart moyen aux mesures ===")
    for name, m in obs.misfit(d).items():
        print(f"    {name:<24s} {m:8.2f} sigma")
    if k < na:
        m = esmda_update(np.load(folder / "m.npy"), d, obs.d_obs, obs.C_D, na, _rng(s["graine"], k + 1))
        nxt = iteration_dir(s["dossier"], k + 1)
        nxt.mkdir(exist_ok=True)
        _save_parameters(cfg["prior"], nxt, m)
    _save(folder / "d.npy", lambda f: np.save(f, d))  # en dernier : l'itération k est finie


SEUIL_CONVERGENCE = 2.0                              # sigma


def alerte_convergence(ecarts, iterations):
    """Message si l'écart du posterior aux mesures dépasse SEUIL_CONVERGENCE sigma pour une série."""
    loin = {n: e for n, e in ecarts.items() if e > SEUIL_CONVERGENCE}
    if not loin:
        return None
    detail = ", ".join(f"{n} ({e:.2f} sigma)" for n, e in loin.items())
    return (f"ATTENTION : l'inversion n'a pas convergé. Écart du posterior aux mesures supérieur à "
            f"{SEUIL_CONVERGENCE:g} sigma pour : {detail}.\nAugmentez `iterations` (actuellement {iterations}) "
            f"et relancez dans un nouveau dossier (clé `dossier`), ou après avoir supprimé l'ancien.")


def run(cfg, calcul):
    """Lance ou reprend l'inversion : Na mises à jour (α = Na à chaque fois), puis le posterior."""
    na = cfg["esmda"]["iterations"]
    init(cfg)
    for k in range(finished(cfg), na + 1):
        print(f"\n--- Calcul de l'{'ensemble posterior' if k == na else f'itération {k}'} ---", flush=True)
        compute(cfg, calcul, k)
        update(cfg, k)
    post = iteration_dir(cfg["esmda"]["dossier"], na)
    print(f"\nInversion terminée : {na} itérations, posterior dans {post}")
    alerte = alerte_convergence(cfg["sorties"].misfit(np.load(post / "d.npy")), na)
    if alerte:
        print(f"\n{alerte}")
