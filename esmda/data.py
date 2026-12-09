"""Mesures, et construction des données prédites d à partir de sorties.npz.

Chaque série mesurée est un fichier texte à 2 colonnes (abscisse, valeur) : l'abscisse peut
être un temps ou n'importe quoi d'autre. Le code de calcul fournit, pour chaque série, sa
courbe calculée sur l'abscisse de son choix ; elle est interpolée aux abscisses de mesure.
Une mesure scalaire (une seule valeur, sans abscisse) attend du code une valeur par calcul.
Les mesures ne sont jamais modifiées. d empile les séries dans l'ordre du YAML.
"""
import warnings
from dataclasses import dataclass

import numpy as np


@dataclass
class Series:
    name: str
    x: np.ndarray | None    # abscisses des mesures ; None pour une mesure scalaire
    values: np.ndarray      # valeurs mesurées
    sigma: float            # écart-type de l'erreur de mesure


def load_series(name, path, sigma):
    """Lit une série mesurée : 2 colonnes, abscisses strictement croissantes."""
    with warnings.catch_warnings():                  # fichier vide : message plus bas
        warnings.simplefilter("ignore", UserWarning)
        try:
            data = np.loadtxt(path, ndmin=2)
        except ValueError as e:
            raise ValueError(f"Série « {name} » : impossible de lire « {path} » ({e}).") from None
    if data.size == 0:
        raise ValueError(f"Série « {name} » : le fichier « {path} » ne contient aucune mesure.")
    if data.shape[1] != 2:
        raise ValueError(f"Série « {name} » : 2 colonnes attendues (abscisse, valeur) dans « {path} », "
                         f"{data.shape[1]} trouvées.")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Série « {name} » : valeurs manquantes ou invalides (NaN) dans « {path} ».")
    x, values = data.T
    if np.any(np.diff(x) <= 0):
        raise ValueError(f"Série « {name} » : les abscisses doivent être strictement croissantes dans « {path} ».")
    return Series(name, x, values, sigma)


class Observations:
    """Toutes les séries, empilées en un vecteur d_obs (Nd,), de covariance de bruit C_D (Nd,) (diagonale)."""

    def __init__(self, series):
        self.series = series
        self.slices, start = {}, 0
        for s in series:
            self.slices[s.name] = slice(start, start + s.values.size)
            start += s.values.size
        self.size = start                                                       # Nd
        self.d_obs = np.concatenate([s.values for s in series])
        self.C_D = np.concatenate([np.full(s.values.size, s.sigma**2) for s in series])

    def d_from_sorties(self, sorties, ne):
        """sorties : {« nom » : (Ne, n), « nom.abscisse » : (n,)} -> d (Ne, Nd), aux abscisses de mesure ;
        pour une mesure scalaire, {« nom » : (Ne,)} sans abscisse."""
        blocks = []
        for s in self.series:
            if s.x is None:
                blocks.append(self._scalar(sorties, s, ne))
                continue
            for key in (s.name, f"{s.name}.abscisse"):
                if key not in sorties:
                    raise ValueError(f"sorties.npz : « {key} » manquant (séries attendues : "
                                     f"{', '.join(s.name for s in self.series)}).")
            y, x = np.asarray(sorties[s.name], dtype=float), np.asarray(sorties[f"{s.name}.abscisse"], dtype=float)
            if x.ndim != 1 or y.shape != (ne, x.size):
                raise ValueError(f"sorties.npz, série « {s.name} » : valeurs de forme {y.shape}, abscisse de forme "
                                 f"{x.shape} ; attendu ({ne}, n) et (n,) : une ligne par calcul, un point par abscisse.")
            if np.any(np.diff(x) <= 0):
                raise ValueError(f"sorties.npz, série « {s.name} » : l'abscisse doit être strictement croissante.")
            if s.x[0] < x[0] or s.x[-1] > x[-1]:
                raise ValueError(f"sorties.npz, série « {s.name} » : la courbe calculée couvre [{x[0]:.6g}, {x[-1]:.6g}], "
                                 f"les mesures vont de {s.x[0]:.6g} à {s.x[-1]:.6g}.")
            bad = ~np.all(np.isfinite(y), axis=1)
            if bad.any():
                raise ValueError(f"sorties.npz, série « {s.name} » : valeurs NaN ou infinies pour les calculs "
                                 f"{np.flatnonzero(bad)[:10].tolist()}.")
            blocks.append(np.stack([np.interp(s.x, x, row) for row in y]))
        return np.hstack(blocks)

    def _scalar(self, sorties, s, ne):
        if s.name not in sorties:
            raise ValueError(f"sorties.npz : « {s.name} » manquant (séries attendues : "
                             f"{', '.join(s.name for s in self.series)}).")
        if f"{s.name}.abscisse" in sorties:
            raise ValueError(f"sorties.npz, série « {s.name} » : mesure scalaire, pas d'abscisse attendue "
                             f"(retirez « {s.name}.abscisse »).")
        y = np.asarray(sorties[s.name], dtype=float)
        if y.shape != (ne,):
            raise ValueError(f"sorties.npz, série « {s.name} » : valeurs de forme {y.shape} ; attendu ({ne},) : "
                             f"une valeur par calcul (mesure scalaire).")
        bad = ~np.isfinite(y)
        if bad.any():
            raise ValueError(f"sorties.npz, série « {s.name} » : valeurs NaN ou infinies pour les calculs "
                             f"{np.flatnonzero(bad)[:10].tolist()}.")
        return y[:, None]

    def misfit(self, d):
        """Écart moyen calcul / mesures en unités de sigma, par série (≈ 1 : ajusté au bruit près)."""
        r = (d - self.d_obs) / np.sqrt(self.C_D)
        return {s.name: float(np.sqrt((r[:, self.slices[s.name]] ** 2).mean(1)).mean()) for s in self.series}
