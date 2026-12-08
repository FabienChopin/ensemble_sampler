"""Fabrique des mesures synthétiques pour un fichier de configuration, avec le simulateur jouet.

    python generer_donnees.py config.yaml [--graine 2024]

1. tire UNE « vérité » dans le prior défini par le YAML (sections abscisses et parametres) ;
2. la simule avec simulateur_jouet.py ;
3. écrit, pour chaque série de la section sorties, un fichier de mesures bruitées (bruit
   gaussien d'écart-type sigma, ~200 instants tirés au hasard) au chemin « mesures » du YAML ;
4. écrit la vérité dans mesures/parametres_vrais.npz (pour `esmda results --verite`).

Les séries s'arrêtent à des instants différents (la 1re à la fin, les suivantes un peu
avant) pour montrer qu'esmda gère des séries de longueurs différentes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # esmda, sans installation
sys.path.insert(0, str(HERE))

from esmda.config import load_prior            # noqa: E402
from simulateur_jouet import simulate          # noqa: E402

N_MESURES = 200


def generate(config, seed=2024):
    config = Path(config)
    prior = load_prior(config)
    series = yaml.safe_load(config.read_text(encoding="utf-8"))["sorties"]
    rng = np.random.default_rng(seed)

    truth = prior.to_physical(prior.sample_m(1, rng))                     # {nom: (1, …)}
    truth.update({f"{p.name}.abscisse": p.abscissa for p in prior.params if p.abscissa is not None})
    sim = simulate(truth, 1)

    for k, (name, d) in enumerate(series.items()):
        t = sim[f"{name}.abscisse"]
        end = t[-1] * max(0.5, 1 - 0.15 * k)
        times = np.unique(np.round(rng.uniform(0, end, N_MESURES), 3))
        times = times[times > 0]
        values = np.interp(times, t, sim[name][0]) + rng.normal(0, float(d["sigma"]), times.size)
        path = config.parent / d["mesures"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, np.c_[times, values], fmt="%.3f %.4f",
                   header=f"temps_s  temperature_K   ({name}, données synthétiques : simulateur jouet "
                          f"+ bruit sigma = {d['sigma']} K, graine {seed})")
        print(f"  {name:<24s} {times.size} mesures jusqu'à {times[-1]:.1f} s -> {path}")
    out = config.parent / "mesures" / "parametres_vrais.npz"
    np.savez(out, **{p.name: truth[p.name][0] for p in prior.params})
    print(f"  vérité ({len(prior.params)} paramètre(s)) -> {out}")
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--graine", type=int, default=2024)
    a = ap.parse_args()
    generate(a.config, a.graine)
