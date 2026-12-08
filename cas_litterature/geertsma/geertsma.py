"""Subsidence au-dessus d'un réservoir en disque (Geertsma 1973), tel qu'implémenté par dageo
(dageo/geertsma.py, classe Geertsma, méthode _disc_solution ; licence Apache-2.0,
github.com/tuda-geo/dageo). Formule recopiée sans la dépendance torch du module d'origine,
et vectorisée sur les calculs. Énoncé : exemple examples/geertsma_parameter_estimation.py.
"""
import numpy as np

P0, P_DROP = 20.0e6, 5.0e6
P_FIELD = P0 - P_DROP                       # pression uniforme dans le réservoir
VRAI = {"profondeur": 2000.0, "rayon": 1000.0, "epaisseur": 50.0, "cm": 1.0e-9, "nu": 0.25}
BORNES = {"profondeur": (1500.0, 2500.0), "rayon": (500.0, 1500.0), "epaisseur": (20.0, 100.0),
          "cm": (0.5e-9, 2.0e-9), "nu": (0.15, 0.35)}
NOBS, OBS_RANGE, DSTD = 21, 3000.0, 0.0005

_x = np.linspace(-OBS_RANGE, OBS_RANGE, NOBS)
X_GRID, Y_GRID = np.meshgrid(_x, _x)
POINTS = np.column_stack((X_GRID.flatten(), Y_GRID.flatten()))   # (441, 2), ordre de l'exemple


def subsidence(profondeur, rayon, epaisseur, cm, nu):
    """Arguments de forme (n,) -> subsidence (n, 441) en m (même formule que dageo, r = 0 compris)."""
    a = [np.atleast_1d(np.asarray(v, dtype=float))[:, None] for v in (profondeur, rayon, epaisseur, cm, nu)]
    profondeur, rayon, epaisseur, cm, nu = a
    r2 = (POINTS**2).sum(1)[None, :]
    compaction = cm * (P_FIELD - P0) * np.pi * rayon**2 * epaisseur
    return (compaction * (3 - 4 * nu) * profondeur / (2 * np.pi)
            * ((r2 + profondeur**2) ** -1.5 - (r2 + profondeur**2 + rayon**2) ** -1.5))


def mesures():
    """Comme l'exemple : rng(4242), premier tirage = bruit de mesure. Renvoie aussi rng."""
    rng = np.random.default_rng(4242)
    vrai = subsidence(**VRAI)[0]
    return vrai + rng.normal(0, DSTD, size=vrai.shape), rng
