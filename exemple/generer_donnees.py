"""Fabrique des mesures synthétiques pour un fichier de configuration, avec le simulateur jouet.

    python generer_donnees.py config.yaml [--graine 2024] [--sigma 2.0]

1. tire UNE « vérité » dans le prior défini par le YAML (sections abscisses et parametres) ;
2. la simule avec simulateur_jouet.py ;
3. écrit, pour chaque série de la section sorties, un fichier de mesures bruitées (bruit
   gaussien d'écart-type sigma, ~200 instants tirés au hasard) au chemin « mesures » du YAML ;
   avec « sigma: derniere_colonne », le sigma de chaque mesure (--sigma, multiplié par un
   facteur tiré entre 0,5 et 2) est écrit en 3ᵉ colonne ;
4. écrit la vérité dans mesures/parametres_vrais.npz (pour `esmda results --verite`).

Les capteurs ne mesurent pas tous jusqu'au bout (règles fixes de l'exemple, comme la physique
du simulateur jouet) :
- la température de surface (pyromètre) n'est plus disponible après 20 s ;
- un thermocouple est hors service dès que sa vraie température dépasse 1000 K : les plus
  chauds, près de la surface, meurent les premiers ;
- les autres séries vont jusqu'à la fin de la simulation.
esmda gère ainsi des séries de longueurs différentes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # esmda, sans installation
sys.path.insert(0, str(HERE))

from esmda.config import _yaml, load_prior     # noqa: E402
from simulateur_jouet import simulate          # noqa: E402

N_MESURES = 200
FIN_SURFACE = 20.0          # s : la température de surface n'est plus mesurée ensuite
T_MORT_THERMOCOUPLE = 1000.0   # K : un thermocouple meurt quand sa vraie température dépasse ce seuil


def fin_de_mesure(name, t, T):
    """Dernier instant où le capteur « name » mesure, d'après sa vraie température T(t)."""
    if name == "temperature_de_surface":
        return min(FIN_SURFACE, t[-1])
    if name.startswith("thermocouple") and T.max() > T_MORT_THERMOCOUPLE:
        return t[np.argmax(T > T_MORT_THERMOCOUPLE)]
    return t[-1]


def generate(config, seed=2024, sigma_fichier=2.0):
    config = Path(config)
    prior = load_prior(config)
    series = _yaml(config)["sorties"]
    rng = np.random.default_rng(seed)

    truth = prior.to_physical(prior.sample_m(1, rng))                     # comme parametres.npz, 1 calcul
    sim = simulate(truth, 1)

    for name, d in series.items():
        if "mesures" not in d:
            print(f"  {name:<24s} mesure scalaire (« valeur ») : le simulateur jouet ne la calcule pas, "
                  f"rien d'écrit (la valeur est dans le YAML).")
            continue
        if name not in sim:
            sys.exit(f"Série « {name} » : le simulateur jouet ne calcule que {', '.join(n for n in sim if '.' not in n)}.")
        t = sim[f"{name}.abscisse"]
        end = fin_de_mesure(name, t, sim[name][0])
        times = np.unique(np.round(rng.uniform(0, end, N_MESURES), 3))
        times = times[times > 0]
        par_mesure = d.get("sigma") == "derniere_colonne"
        sigma = sigma_fichier * rng.uniform(0.5, 2.0, times.size) if par_mesure else np.full(times.size, float(d["sigma"]))
        values = np.interp(times, t, sim[name][0]) + rng.normal(0, sigma)
        path = config.parent / d["mesures"]
        path.parent.mkdir(parents=True, exist_ok=True)
        bruit = "sigma de chaque mesure en 3e colonne" if par_mesure else f"sigma = {d['sigma']} K"
        np.savetxt(path, np.c_[times, values, sigma] if par_mesure else np.c_[times, values],
                   fmt="%.3f %.4f %.4f" if par_mesure else "%.3f %.4f",
                   header=f"temps_s  temperature_K{'  sigma_K' if par_mesure else ''}   ({name}, données "
                          f"synthétiques : simulateur jouet + bruit {bruit}, graine {seed})")
        print(f"  {name:<24s} {times.size} mesures jusqu'à {times[-1]:.1f} s -> {path}")
    out = config.parent / "mesures" / "parametres_vrais.npz"
    np.savez(out, **{p.name: truth[p.name][0] for p in prior.params})
    print(f"  vérité ({len(prior.params)} paramètre(s)) -> {out}")
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--graine", type=int, default=2024)
    ap.add_argument("--sigma", type=float, default=2.0, help="sigma de base pour « sigma: derniere_colonne »")
    a = ap.parse_args()
    generate(a.config, a.graine, a.sigma)
