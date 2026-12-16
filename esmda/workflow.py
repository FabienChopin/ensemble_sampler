"""`esmda run`: the steps of an ES-MDA inversion.

esmda cannot run the simulation code: it executes the commands of
calcul.yaml. Between esmda and the code there are only two files per
iteration k, whose contents are identified by name (the names of the YAML):

    iteration_k/parametres.npz   written by esmda, read by the commands
        "nom"            parameter values, (Ne,) for a scalar,
                         (Ne, n) for a curve
        "nom.abscisse"   (n,): abscissa of a curve
    iteration_k/sorties.npz      written by the commands, read by esmda
        "nom"            computed curve for the measured series "nom",
                         (Ne, n), or (Ne,) for a scalar measurement
                         ("valeur" in the YAML)
        "nom.abscisse"   (n,): abscissas where the code computed it
                         (not for a scalar measurement)

Working folder ("esmda > dossier"):

    config.yaml      copy of the configuration
    empreinte.txt    fingerprint of the configuration (resuming is
                     refused if it changed)
    iteration_k/     m.npy            parameters m (Ne, Nm), Gaussian:
                                      what ES-MDA updates
                     parametres.npz   physical values, by name
                     sorties.npz
                     d.npy            predicted data d = g(m), at the
                                      measurement abscissas (Ne, Nd)
    iteration_Na/    posterior

Progress: iteration k is finished when iteration_k/d.npy exists (written
last). Each step has its own random generator: running `esmda run` again
resumes where it stopped, with the same results. One `esmda run` at a time
per folder (not checked).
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
    """Error while running the inversion; the message tells what to do."""


def iteration_dir(root, k):
    """Return the folder of iteration k in the working folder root."""
    return Path(root) / f"iteration_{k}"


def _rng(seed, step):
    return np.random.default_rng([seed, step])


def _save(path, write):
    """Write the file in one go: if it exists, it is complete."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    tmp.replace(path)


def _save_parameters(prior, folder, m):
    _save(folder / "m.npy", lambda f: np.save(f, m))
    _save(
        folder / "parametres.npz",
        lambda f: np.savez(f, **prior.to_physical(m)),
    )


def finished(cfg):
    """Return the number of finished iterations (0 … Na + 1)."""
    root, k = cfg["esmda"]["dossier"], 0
    while (iteration_dir(root, k) / "d.npy").exists():
        k += 1
    return k


def init(cfg):
    """Prepare the working folder and draw the prior.

    Does nothing if it is already done.
    """
    s, prior = cfg["esmda"], cfg["prior"]
    root = s["dossier"]
    stamp = root / "empreinte.txt"
    digest = hashlib.sha256(cfg["fingerprint"].encode()).hexdigest()
    if cfg["path"].is_relative_to(root):
        raise RunError(
            f"Le dossier de travail « {root} » contient le fichier de "
            f"configuration : choisissez un sous-dossier dédié, par exemple "
            f"« resultats »."
        )
    if stamp.exists():
        if stamp.read_text().strip() != digest:
            raise RunError(
                f"La configuration (YAML, fichiers de référence ou de "
                f"mesures) a changé depuis le début de l'inversion dans "
                f"« {root} ». Remettez les fichiers d'origine (copie du YAML "
                f"dans {root / 'config.yaml'}) ou changez « esmda > dossier » "
                f"pour une nouvelle inversion."
            )
    elif root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise RunError(
            f"« {root} » existe déjà et n'est pas une inversion ES-MDA : "
            f"changez « esmda > dossier »."
        )
    else:
        root.mkdir(parents=True, exist_ok=True)
        # First: a non-empty folder without a fingerprint is refused.
        stamp.write_text(digest + "\n")
    if not (root / "config.yaml").exists():
        shutil.copy(cfg["path"], root / "config.yaml")
    folder0 = iteration_dir(root, 0)
    if not (folder0 / "parametres.npz").exists():
        folder0.mkdir(exist_ok=True)
        m = prior.sample_m(s["membres"], _rng(s["graine"], 0))
        _save_parameters(prior, folder0, m)
        print(
            f"Prior : {s['membres']} membres -> "
            f"{folder0 / 'parametres.npz'}"
        )


def compute(cfg, calcul, k):
    """Run the commands of calcul.yaml for iteration k.

    Skipped if sorties.npz already exists.
    """
    s = cfg["esmda"]
    folder = iteration_dir(s["dossier"], k)
    if (folder / "sorties.npz").exists():
        print(f"  sorties.npz déjà présent dans {folder}, calcul non relancé.")
        return
    env = dict(
        os.environ,
        DOSSIER=str(folder),
        ITERATION=str(k),
        MEMBRES=str(s["membres"]),
        ITERATIONS=str(s["iterations"]),
        PATH=os.pathsep.join(
            [str(Path(sys.executable).parent), os.environ.get("PATH", "")]
        ),
    )
    for command in calcul["commandes"]:
        print(f"  calcul : {command}", flush=True)
        code = subprocess.run(
            ["bash", "-c", command], cwd=calcul["path"].parent, env=env
        ).returncode
        if code != 0:
            raise RunError(
                f"Itération {k} : la commande de calcul a échoué (code de "
                f"retour {code}).\nCommande : {command}\nCorrigez puis "
                f"relancez `esmda run` : l'inversion reprendra à cette "
                f"itération."
            )


def update(cfg, k):
    """Read sorties.npz of iteration k and compute d from it.

    If k < Na, also updates the ensemble and writes iteration k + 1. Marks
    k as finished last.
    """
    s, obs = cfg["esmda"], cfg["sorties"]
    na, folder = s["iterations"], iteration_dir(s["dossier"], k)
    out_path = folder / "sorties.npz"
    if not out_path.exists():
        raise RunError(
            f"{out_path} est absent : les commandes de calcul.yaml doivent "
            f"l'écrire."
        )
    try:
        with np.load(out_path) as sorties:
            d = obs.d_from_sorties(sorties, s["membres"])
    except Exception as e:  # wrong name or shape, NaN, truncated file…
        out_path.replace(folder / "sorties.invalide.npz")
        raise RunError(
            f"Itération {k} : {e}\nFichier renommé sorties.invalide.npz "
            f"pour examen. Corrigez puis relancez `esmda run` : les calculs "
            f"de cette itération seront refaits."
        ) from None
    title = "Posterior" if k == na else f"Itération {k + 1}/{na}"
    print(f"=== {title} : écart moyen aux mesures ===")
    w = max(24, *(len(n) + 1 for n in obs.slices))
    for name, m in obs.misfit(d).items():
        print(f"    {name:<{w}s} {m:8.2f} sigma")
    if k < na:
        m = esmda_update(
            np.load(folder / "m.npy"),
            d,
            obs.d_obs,
            obs.C_D,
            na,
            _rng(s["graine"], k + 1),
        )
        nxt = iteration_dir(s["dossier"], k + 1)
        nxt.mkdir(exist_ok=True)
        _save_parameters(cfg["prior"], nxt, m)
    # Last: iteration k is finished.
    _save(folder / "d.npy", lambda f: np.save(f, d))


def run(cfg, calcul):
    """Run or resume the inversion.

    Na updates (α = Na each time), then the posterior.

    Args:
        cfg: The configuration, from config.load_config.
        calcul: The commands, from config.load_calcul.
    """
    na = cfg["esmda"]["iterations"]
    init(cfg)
    for k in range(finished(cfg), na + 1):
        what = "ensemble posterior" if k == na else f"itération {k}"
        print(f"\n--- Calcul de l'{what} ---", flush=True)
        compute(cfg, calcul, k)
        update(cfg, k)
    post = iteration_dir(cfg["esmda"]["dossier"], na)
    print(f"\nInversion terminée : {na} itérations, posterior dans {post}")
