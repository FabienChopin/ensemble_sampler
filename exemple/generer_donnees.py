"""Fabrique des mesures synthétiques pour un fichier de configuration, avec le simulateur jouet.

    python generer_donnees.py config.yaml [--graine 2024]

1. tire UNE « vérité » dans le prior défini par le YAML (sections grilles et parametres) ;
2. la simule avec simulateur_jouet.py aux positions des capteurs (section donnees) ;
3. écrit, pour chaque série, un fichier de mesures bruitées (bruit gaussien d'écart-type
   sigma, ~200 instants tirés au hasard) au chemin « fichier » indiqué dans le YAML ;
4. écrit la vérité dans mesures/parametres_vrais.npy (pour `esmda results --verite`).

Les séries s'arrêtent à des instants différents (la 1re à la fin de la grille, les
suivantes un peu avant) pour montrer qu'esmda gère des séries de longueurs différentes.

Changer les paramètres à estimer (en ajouter, en retirer) = modifier le YAML puis relancer
ce script : les mesures et la vérité sont refaites pour ces paramètres-là.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # esmda, sans installation
sys.path.insert(0, str(HERE))

from esmda.config import load_parameters      # noqa: E402
from esmda.prior import Prior                 # noqa: E402
from simulateur_jouet import simulate         # noqa: E402

N_MESURES = 200


def generate(config, seed=2024):
    config = Path(config)
    grids, prior = load_parameters(config)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    series = raw["donnees"]
    rng = np.random.default_rng(seed)

    truth = Prior.to_physical(prior.sample_u(1, rng))[0]
    layout = [(c.name, c.grid_name, prior.slices[c.name].start, c.size) for c in prior.curves]
    positions = [float(d["position"]) for d in series.values()]
    t, T = grids["temps"], grids["temperature"]
    sim = simulate(truth[None], layout, positions, t, T)[0]          # (capteurs, temps)

    for k, (name, d) in enumerate(series.items()):
        end = t[-1] * max(0.5, 1 - 0.15 * k)
        times = np.unique(np.round(rng.uniform(0, end, N_MESURES), 3))
        times = times[times > 0]
        values = np.interp(times, t, sim[k]) + rng.normal(0, float(d["sigma"]), times.size)
        path = config.parent / d["fichier"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, np.c_[times, values], fmt="%.3f %.4f",
                   header=f"temps_s  temperature_K   ({name}, données synthétiques : simulateur jouet "
                          f"+ bruit sigma = {d['sigma']} K, graine {seed})")
        print(f"  {name:<24s} {times.size} mesures jusqu'à {times[-1]:.1f} s -> {path}")
    out = config.parent / "mesures" / "parametres_vrais.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, truth)
    print(f"  vérité ({truth.size} valeurs, {len(prior.curves)} paramètre(s)) -> {out}")
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--graine", type=int, default=2024)
    a = ap.parse_args()
    generate(a.config, a.graine)
