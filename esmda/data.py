"""Mesures, et construction des données prédites d à partir de sorties_code.npy.

Chaque série est un fichier texte à 2 colonnes (temps en s, température en K), avec sa propre
fin. Les mesures ne sont jamais modifiées : c'est la simulation, connue sur la grille de temps,
qui est interpolée aux instants de mesure. d empile les séries dans l'ordre du YAML.
"""
import warnings
from dataclasses import dataclass

import numpy as np


@dataclass
class Series:
    name: str
    times: np.ndarray       # instants de mesure (s)
    values: np.ndarray      # températures mesurées (K)
    sigma: float            # écart-type de l'erreur de mesure (K)
    position: float         # position du capteur, dans l'unité du code


def load_series(name, path, sigma, position, t_grid):
    """Lit une série et vérifie qu'elle tient dans la grille de temps."""
    with warnings.catch_warnings():                  # fichier vide : message plus bas
        warnings.simplefilter("ignore", UserWarning)
        try:
            data = np.loadtxt(path, ndmin=2)
        except ValueError as e:
            raise ValueError(f"Série « {name} » : impossible de lire « {path} » ({e}).") from None
    if data.size == 0:
        raise ValueError(f"Série « {name} » : le fichier « {path} » ne contient aucune mesure.")
    if data.shape[1] != 2:
        raise ValueError(f"Série « {name} » : 2 colonnes attendues (temps, température) dans « {path} », "
                         f"{data.shape[1]} trouvées.")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Série « {name} » : valeurs manquantes ou invalides (NaN) dans « {path} ».")
    times, values = data.T
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"Série « {name} » : les temps doivent être strictement croissants dans « {path} ».")
    if times[0] < t_grid[0] or times[-1] > t_grid[-1]:
        raise ValueError(
            f"Série « {name} » : les mesures vont de {times[0]:.6g} s à {times[-1]:.6g} s, mais la simulation "
            f"ne couvre que [{t_grid[0]:.6g}, {t_grid[-1]:.6g}] s. Augmentez « grilles > temps > fin » "
            f"ou retirez les mesures hors de cet intervalle."
        )
    return Series(name, times, values, sigma, position)


class Observations:
    """Toutes les séries, empilées en un vecteur d_obs (Nd,), de covariance de bruit C_D (Nd,) (diagonale)."""

    def __init__(self, series, t_grid):
        self.series, self.t_grid = series, t_grid
        self.slices, start = {}, 0
        for s in series:
            self.slices[s.name] = slice(start, start + s.times.size)
            start += s.times.size
        self.size = start                                                       # Nd
        self.d_obs = np.concatenate([s.values for s in series])
        self.C_D = np.concatenate([np.full(s.times.size, s.sigma**2) for s in series])

    def d_from_sorties(self, sorties, ne):
        """sorties_code.npy (Ne, N séries, points de la grille de temps) -> d (Ne, Nd), données prédites aux instants de mesure.

        sorties[m, k, j] : membre m, série k (ordre du YAML), instant j de la grille."""
        expected = (ne, len(self.series), self.t_grid.size)
        if sorties.shape != expected:
            raise ValueError(
                f"sorties_code.npy de forme {sorties.shape}, attendue {expected} = (membres, séries, instants de la "
                f"grille de temps, t = 0 compris), séries dans l'ordre du YAML (= ordre de positions.txt)."
            )
        bad = ~np.all(np.isfinite(sorties), axis=(1, 2))
        if bad.any():
            raise ValueError(f"sorties_code.npy : valeurs NaN ou infinies pour les membres {np.flatnonzero(bad)[:10].tolist()}.")
        return np.hstack([
            np.stack([np.interp(s.times, self.t_grid, sorties[m, k]) for m in range(ne)])
            for k, s in enumerate(self.series)
        ])

    def misfit(self, d):
        """Écart moyen simulation / mesures en unités de sigma, par série (≈ 1 : ajusté au bruit près)."""
        r = (d - self.d_obs) / np.sqrt(self.C_D)
        return {s.name: float(np.sqrt((r[:, self.slices[s.name]] ** 2).mean(1)).mean()) for s in self.series}

    def write_positions(self, path):
        """positions.txt : une position par ligne, dans l'ordre du YAML (= ordre de sorties_code.npy)."""
        np.savetxt(path, [s.position for s in self.series], fmt="%.17g")
