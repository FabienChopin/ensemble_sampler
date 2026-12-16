"""Make synthetic measurements for a configuration, with the toy simulator.

    python generer_donnees.py config.yaml [--graine 2024] [--sigma 2.0]

1. draws ONE "truth" from the prior defined by the YAML (sections abscisses
   and parametres);
2. simulates it with simulateur_jouet.py;
3. writes, for each series of the sorties section, a file of noisy
   measurements (Gaussian noise of standard deviation sigma, ~200 times
   drawn at random) at the « mesures » path of the YAML; with
   « sigma: derniere_colonne », the sigma of each measurement (--sigma,
   times a factor drawn between 0.5 and 2) is written in a 3rd column;
4. writes the truth to mesures/parametres_vrais.npz (for
   `esmda results --verite`).

Fixed rule of the example, like the physics of the toy simulator: a sensor
(pyrometer at the surface or thermocouple) is out of order as soon as its
true temperature exceeds 1000 K. The hottest, near the surface, die first;
a sensor that stays below 1000 K measures until the end. esmda thus handles
series of different lengths.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # esmda, without installation
sys.path.insert(0, str(HERE))

from simulateur_jouet import simulate  # noqa: E402

from esmda.config import _yaml, load_prior  # noqa: E402

N_MEASUREMENTS = 200
T_DEATH = 1000.0  # K: a sensor dies when its true temperature exceeds this


def end_of_measurement(t, T):
    """Return the last time a sensor measures, from its true T(t)."""
    return t[np.argmax(T > T_DEATH)] if T.max() > T_DEATH else t[-1]


def generate(config, seed=2024, file_sigma=2.0):
    """Write the synthetic measurements and the truth.

    Args:
        config: The inversion YAML.
        seed: Seed of the random generator.
        file_sigma: Base sigma for « sigma: derniere_colonne ».

    Returns:
        The truth, like parametres.npz for one run.
    """
    config = Path(config)
    prior = load_prior(config)
    series = _yaml(config)["sorties"]
    rng = np.random.default_rng(seed)

    # Like parametres.npz, 1 run.
    truth = prior.to_physical(prior.sample_m(1, rng))
    sim = simulate(truth, 1)

    for name, d in series.items():
        if "mesures" not in d:
            print(
                f"  {name:<24s} mesure scalaire (« valeur ») : le simulateur "
                f"jouet ne la calcule pas, rien d'écrit (la valeur est dans "
                f"le YAML)."
            )
            continue
        if name not in sim:
            computed = ", ".join(n for n in sim if "." not in n)
            sys.exit(
                f"Série « {name} » : le simulateur jouet ne calcule que "
                f"{computed}."
            )
        t = sim[f"{name}.abscisse"]
        end = end_of_measurement(t, sim[name][0])
        times = np.unique(np.round(rng.uniform(0, end, N_MEASUREMENTS), 3))
        times = times[times > 0]
        per_measurement = d.get("sigma") == "derniere_colonne"
        if per_measurement:
            sigma = file_sigma * rng.uniform(0.5, 2.0, times.size)
        else:
            sigma = np.full(times.size, float(d["sigma"]))
        values = np.interp(times, t, sim[name][0]) + rng.normal(0, sigma)
        path = config.parent / d["mesures"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if per_measurement:
            noise = "sigma de chaque mesure en 3e colonne"
            columns, fmt = np.c_[times, values, sigma], "%.3f %.4f %.4f"
        else:
            noise = f"sigma = {d['sigma']} K"
            columns, fmt = np.c_[times, values], "%.3f %.4f"
        sigma_column = "  sigma_K" if per_measurement else ""
        np.savetxt(
            path,
            columns,
            fmt=fmt,
            header=f"temps_s  temperature_K{sigma_column}   ({name}, données "
            f"synthétiques : simulateur jouet + bruit {noise}, graine {seed})",
        )
        print(
            f"  {name:<24s} {times.size} mesures jusqu'à {times[-1]:.1f} s "
            f"-> {path}"
        )
    out = config.parent / "mesures" / "parametres_vrais.npz"
    np.savez(out, **{p.name: truth[p.name][0] for p in prior.params})
    print(f"  vérité ({len(prior.params)} paramètre(s)) -> {out}")
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Fabrique des mesures synthétiques pour un fichier de "
        "configuration, avec le simulateur jouet."
    )
    ap.add_argument("config")
    ap.add_argument("--graine", type=int, default=2024)
    ap.add_argument(
        "--sigma",
        type=float,
        default=2.0,
        help="sigma de base pour « sigma: derniere_colonne »",
    )
    a = ap.parse_args()
    generate(a.config, a.graine, a.sigma)
