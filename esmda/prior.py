"""Définition du prior : des courbes strictement positives, décrites par une bande à 95 %.

Chaque paramètre est une courbe discrétisée sur une grille (temps ou température).
L'utilisateur décrit la bande où doivent se trouver 95 % des valeurs, de trois façons :
    - entre A et B                    -> bande [A, B]
    - référence ± x %                 -> bande [ref·(1 - x/100), ref·(1 + x/100)]
    - référence ± x (unités du param.) -> bande [ref - x, ref + x]

Construction (identique pour les trois) :
    u = log(x) est gaussien, de médiane log√(lo·hi) et d'écart-type (log hi - log lo)/4,
    corrélé le long de la grille (noyau et longueur de corrélation choisis par l'utilisateur).
    x = exp(u) est donc toujours > 0, et 95 % des valeurs tombent dans [lo, hi].

ES-MDA travaille sur u (espace « log »), le code de calcul reçoit x = exp(u).
"""
from dataclasses import dataclass

from pathlib import Path

import numpy as np


@dataclass
class CurvePrior:
    name: str
    grid: np.ndarray          # abscisses (temps ou température)
    lo: np.ndarray            # bord bas de la bande à 95 %
    hi: np.ndarray            # bord haut de la bande à 95 %
    corr_length: float        # longueur de corrélation, dans l'unité de la grille
    kernel: str               # voir KERNELS
    grid_name: str = ""       # « temps » ou « temperature » (nom de la grille dans le YAML)

    def __post_init__(self):
        self.grid = np.asarray(self.grid, dtype=float)
        n = self.grid.size
        self.lo = np.broadcast_to(np.asarray(self.lo, dtype=float), (n,)).copy()
        self.hi = np.broadcast_to(np.asarray(self.hi, dtype=float), (n,)).copy()
        if np.any(self.lo <= 0):
            i = int(np.argmax(self.lo <= 0))
            raise ValueError(
                f"Paramètre « {self.name} » : le bas de la bande vaut {self.lo[i]:.6g} "
                f"en {self.grid[i]:.6g}. Il doit être strictement positif, puisque le "
                f"paramètre est toujours positif. Réduisez l'incertitude ou relevez la borne basse."
            )
        if np.any(self.hi <= self.lo):
            i = int(np.argmax(self.hi <= self.lo))
            raise ValueError(
                f"Paramètre « {self.name} » : le haut de la bande ({self.hi[i]:.6g}) doit être "
                f"supérieur au bas ({self.lo[i]:.6g}), en {self.grid[i]:.6g}."
            )
        if self.kernel not in KERNELS:
            raise ValueError(
                f"Paramètre « {self.name} » : noyau « {self.kernel} » inconnu. "
                f"Choix possibles : {', '.join(KERNELS)}."
            )
        if not self.corr_length > 0:
            raise ValueError(
                f"Paramètre « {self.name} » : la longueur de corrélation doit être > 0 "
                f"(reçu {self.corr_length})."
            )
        self.mean_u = 0.5 * (np.log(self.lo) + np.log(self.hi))
        self.std_u = (np.log(self.hi) - np.log(self.lo)) / 4.0
        self._sqrt_corr = sqrt_correlation(self.grid, self.corr_length, self.kernel)

    @property
    def size(self):
        return self.grid.size

    def sample_u(self, n, rng):
        """n tirages de u = log(x), forme (n, taille de la grille)."""
        xi = rng.standard_normal((n, self.size))
        return self.mean_u + self.std_u * (xi @ self._sqrt_corr.T)


# Fonctions de corrélation, en fonction de h = |Δ| / longueur de corrélation
KERNELS = {
    "gaussien":    lambda h: np.exp(-0.5 * h**2),                                       # très lisse
    "matern52":    lambda h: (1 + np.sqrt(5) * h + 5 * h**2 / 3) * np.exp(-np.sqrt(5) * h),  # 2 fois dérivable
    "matern32":    lambda h: (1 + np.sqrt(3) * h) * np.exp(-np.sqrt(3) * h),            # 1 fois dérivable
    "exponentiel": lambda h: np.exp(-h),                                                # continu, non dérivable
}


def correlation_matrix(grid, ell, kernel):
    h = np.abs(grid[:, None] - grid[None, :]) / ell
    return KERNELS[kernel](h)


def sqrt_correlation(grid, ell, kernel):
    """Racine carrée L (L Lᵀ = C) de la matrice de corrélation, par valeurs propres.

    Pas de Cholesky : il échoue quand des valeurs propres sortent légèrement négatives
    (arrondis machine, fréquent avec le noyau gaussien). On garde TOUTES les valeurs
    propres ; seules les négatives (bruit d'arrondi, ~1e-13) sont remplacées par 0.
    """
    w, V = np.linalg.eigh(correlation_matrix(grid, ell, kernel))
    return V * np.sqrt(np.clip(w, 0.0, None))


# ---------------- constructeurs « utilisateur » ----------------

def between(name, grid, A, B, corr_length, kernel):
    """95 % des valeurs entre A et B, sur toute la grille."""
    return CurvePrior(name, grid, A, B, corr_length, kernel)


def around_reference_percent(name, grid, ref, percent, corr_length, kernel):
    """95 % des valeurs dans référence ± percent %."""
    ref = np.asarray(ref, dtype=float)
    f = percent / 100.0
    return CurvePrior(name, grid, ref * (1 - f), ref * (1 + f), corr_length, kernel)


def around_reference_abs(name, grid, ref, delta, corr_length, kernel):
    """95 % des valeurs dans référence ± delta (unités du paramètre)."""
    ref = np.asarray(ref, dtype=float)
    return CurvePrior(name, grid, ref - delta, ref + delta, corr_length, kernel)


def load_reference(path, grid):
    """Lit un fichier texte à deux colonnes (abscisse, valeur) et l'interpole sur la grille."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 2:
        raise ValueError(
            f"Fichier de référence {path} : 2 colonnes attendues (abscisse, valeur), "
            f"{data.shape[1]} trouvées."
        )
    xs, ys = data[:, 0], data[:, 1]
    if np.any(np.diff(xs) <= 0):
        raise ValueError(f"Fichier de référence {path} : les abscisses doivent être strictement croissantes.")
    grid = np.asarray(grid, dtype=float)
    if grid.min() < xs[0] or grid.max() > xs[-1]:
        raise ValueError(
            f"Fichier de référence {path} : il couvre [{xs[0]:.6g}, {xs[-1]:.6g}] mais la grille "
            f"va de {grid.min():.6g} à {grid.max():.6g}. Le fichier doit couvrir toute la grille."
        )
    return np.interp(grid, xs, ys)


# ---------------- ensemble de paramètres ----------------

class Prior:
    """Tous les paramètres, empilés dans un seul vecteur par membre."""

    def __init__(self, curves):
        names = [c.name for c in curves]
        if len(set(names)) != len(names):
            raise ValueError(f"Noms de paramètres en double : {names}")
        self.curves = list(curves)
        self.slices = {}
        start = 0
        for c in self.curves:
            self.slices[c.name] = slice(start, start + c.size)
            start += c.size
        self.size = start                     # Nx

    def sample_u(self, n, rng):
        """Tirages du prior en espace log, forme (n, Nx). C'est ce que met à jour ES-MDA."""
        return np.hstack([c.sample_u(n, rng) for c in self.curves])

    @staticmethod
    def to_physical(U):
        """Espace log -> valeurs physiques (toujours > 0)."""
        return np.exp(U)

    def write_layout(self, path):
        """Écrit parametres.txt : où se trouve chaque paramètre dans une ligne de x_current.npy."""
        lines = ["# nom  grille  premier_indice  nombre_de_valeurs   (indices à partir de 0, ordre du YAML)"]
        for c in self.curves:
            s = self.slices[c.name]
            lines.append(f"{c.name} {c.grid_name or '-'} {s.start} {s.stop - s.start}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def split(self, X):
        """(n, Nx) -> {nom: (n, taille de la grille)}."""
        return {name: X[:, s] for name, s in self.slices.items()}
