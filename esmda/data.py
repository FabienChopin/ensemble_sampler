"""Données observées et construction de G.

Chaque série mesurée est un fichier texte à 2 colonnes (temps en s, température en K),
avec sa propre fin (troncature). Les mesures ne sont jamais modifiées : c'est la
simulation, connue sur la grille de temps du code, qui est interpolée aux instants
de mesure. G est ensuite l'empilement de toutes les séries, dans l'ordre du YAML.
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
    position: float         # position y du capteur dans le code 1D


def load_series(name, path, sigma, position, t_grid):
    """Lit une série mesurée et vérifie qu'elle est compatible avec la grille de temps."""
    try:
        with warnings.catch_warnings():              # fichier vide : message français plus bas
            warnings.simplefilter("ignore", UserWarning)
            data = np.loadtxt(path, ndmin=2)
    except ValueError as e:
        raise ValueError(f"Série « {name} » : impossible de lire « {path} » ({e}).") from None
    if data.size == 0:
        raise ValueError(f"Série « {name} » : le fichier « {path} » ne contient aucune mesure.")
    if data.shape[1] != 2:
        raise ValueError(
            f"Série « {name} » : 2 colonnes attendues (temps, température) dans « {path} », "
            f"{data.shape[1]} trouvées."
        )
    times, values = data[:, 0], data[:, 1]
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Série « {name} » : valeurs manquantes ou invalides (NaN) dans « {path} ».")
    if np.any(np.diff(times) <= 0):
        i = int(np.argmax(np.diff(times) <= 0)) + 1
        raise ValueError(
            f"Série « {name} » : les temps doivent être strictement croissants "
            f"(ligne {i + 1} de données : {times[i]:.6g} s après {times[i - 1]:.6g} s)."
        )
    t0, t_end = t_grid[0], t_grid[-1]
    if times[0] < t0 or times[-1] > t_end:
        raise ValueError(
            f"Série « {name} » : les mesures vont de {times[0]:.6g} s à {times[-1]:.6g} s, "
            f"mais la simulation ne couvre que [{t0:.6g}, {t_end:.6g}] s. "
            f"Augmentez « grilles > temps > fin » ou retirez les mesures hors de cet intervalle."
        )
    if not sigma > 0:
        raise ValueError(f"Série « {name} » : sigma doit être strictement positif (reçu {sigma}).")
    return Series(name, times, values, float(sigma), float(position))


class Observations:
    """Toutes les séries mesurées, empilées en un seul vecteur d_obs."""

    def __init__(self, series, t_grid):
        names = [s.name for s in series]
        if len(set(names)) != len(names):
            raise ValueError(f"Noms de séries en double : {names}")
        self.series = list(series)
        self.t_grid = np.asarray(t_grid, dtype=float)
        self.slices = {}
        start = 0
        for s in self.series:
            self.slices[s.name] = slice(start, start + s.times.size)
            start += s.times.size
        self.size = start                                            # Nd
        self.d_obs = np.concatenate([s.values for s in self.series])
        self.r_var = np.concatenate([np.full(s.times.size, s.sigma**2) for s in self.series])
        # interpolation linéaire précalculée : valeur(t) = (1-w)·sim[i] + w·sim[i+1]
        self._interp = {s.name: _linear_weights(self.t_grid, s.times) for s in self.series}

    def build_G(self, simulations):
        """simulations : {nom de série: tableau (Ne, points de la grille de temps)} -> G (Ne, Nd)."""
        missing = [s.name for s in self.series if s.name not in simulations]
        if missing:
            raise ValueError(f"Sorties simulées manquantes pour les séries : {', '.join(missing)}.")
        n_t = self.t_grid.size
        blocks, ne = [], None
        for s in self.series:
            sim = np.asarray(simulations[s.name], dtype=float)
            if sim.ndim != 2 or sim.shape[1] != n_t:
                raise ValueError(
                    f"Série « {s.name} » : sortie simulée de forme {sim.shape}, "
                    f"attendue (nombre de membres, {n_t}) — une ligne par membre, "
                    f"une colonne par point de la grille de temps."
                )
            if ne is None:
                ne = sim.shape[0]
            elif sim.shape[0] != ne:
                raise ValueError(
                    f"Série « {s.name} » : {sim.shape[0]} membres, alors que les séries précédentes en ont {ne}."
                )
            bad = ~np.all(np.isfinite(sim), axis=1)
            if bad.any():
                raise ValueError(
                    f"Série « {s.name} » : sortie simulée invalide (NaN ou infini) pour les membres "
                    f"{np.flatnonzero(bad)[:10].tolist()}{' …' if bad.sum() > 10 else ''}."
                )
            i, w = self._interp[s.name]
            blocks.append(sim[:, i] * (1 - w) + sim[:, i + 1] * w)
        return np.hstack(blocks)

    def build_G_from_tc(self, tc, n_members=None):
        """TC.npy de forme (Ne, N séries, points de la grille de temps) -> G (Ne, Nd).

        TC[m, k, j] = température simulée du membre m, au capteur k (ordre de
        positions.txt, donc du YAML), à l'instant j de la grille de temps.
        """
        tc = np.asarray(tc, dtype=float)
        n_s, n_t = len(self.series), self.t_grid.size
        expected = f"({'Ne' if n_members is None else n_members}, {n_s}, {n_t})"
        if tc.ndim != 3:
            raise ValueError(
                f"TC.npy : tableau à {tc.ndim} dimension(s) de forme {tc.shape}, 3 dimensions attendues "
                f"{expected} = (membres, capteurs, instants)."
            )
        if n_members is not None and tc.shape[0] != n_members:
            raise ValueError(f"TC.npy : {tc.shape[0]} membres, alors que l'itération en compte {n_members}.")
        if tc.shape[1] != n_s:
            raise ValueError(
                f"TC.npy : {tc.shape[1]} capteurs (2e dimension), alors que le YAML définit {n_s} séries "
                f"({', '.join(s.name for s in self.series)})."
            )
        if tc.shape[2] != n_t:
            raise ValueError(
                f"TC.npy : {tc.shape[2]} instants (3e dimension), alors que la grille de temps "
                f"en compte {n_t} (t = 0 inclus)."
            )
        return self.build_G({s.name: tc[:, k, :] for k, s in enumerate(self.series)})

    def write_positions(self, path):
        """Écrit positions.txt pour l'extracteur : une position par ligne, dans l'ordre du YAML."""
        np.savetxt(path, [s.position for s in self.series], fmt="%.17g")

    def summary(self):
        """Résumé lisible, une ligne par série."""
        lines = []
        for s in self.series:
            lines.append(
                f"  {s.name:<24s} {s.times.size:6d} mesures, de {s.times[0]:.4g} s à {s.times[-1]:.4g} s, "
                f"sigma = {s.sigma:g} K, position y = {s.position:g}"
            )
        lines.append(f"  Total : {self.size} données (Nd)")
        return "\n".join(lines)


def _linear_weights(grid, times):
    i = np.clip(np.searchsorted(grid, times, side="right") - 1, 0, grid.size - 2)
    w = (times - grid[i]) / (grid[i + 1] - grid[i])
    return i, w
