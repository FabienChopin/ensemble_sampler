"""Prior : des courbes strictement positives, décrites par une bande à 95 %.

Pour chaque courbe, m = log(x) est gaussien, de médiane log√(lo·hi) et d'écart-type
(log hi - log lo)/4, corrélé le long de la grille par un noyau. x = exp(u) est donc toujours
> 0, et 95 % des valeurs tombent dans [lo, hi]. ES-MDA met à jour m (notation d'Emerick & Reynolds), le code reçoit x = exp(m).
"""
from pathlib import Path

import numpy as np

# corrélation en fonction de h = |Δ| / longueur de corrélation
KERNELS = {
    "gaussien":    lambda h: np.exp(-0.5 * h**2),                                            # très lisse
    "matern52":    lambda h: (1 + np.sqrt(5) * h + 5 * h**2 / 3) * np.exp(-np.sqrt(5) * h),  # 2 fois dérivable
    "matern32":    lambda h: (1 + np.sqrt(3) * h) * np.exp(-np.sqrt(3) * h),                 # 1 fois dérivable
    "exponentiel": lambda h: np.exp(-h),                                                     # continu
}


def sqrt_correlation(grid, ell, kernel):
    """L telle que L Lᵀ = C, par valeurs propres : Cholesky échoue sur les valeurs propres
    légèrement négatives (arrondis, fréquent avec le noyau gaussien), mises ici à 0."""
    C = KERNELS[kernel](np.abs(grid[:, None] - grid[None, :]) / ell)
    w, V = np.linalg.eigh(C)
    return V * np.sqrt(np.clip(w, 0.0, None))


class Curve:
    """Un paramètre : une courbe sur une grille, 95 % de ses valeurs dans [lo, hi]."""

    def __init__(self, name, grid_name, grid, lo, hi, kernel, corr_length):
        self.name, self.grid_name, self.grid = name, grid_name, grid
        self.kernel, self.corr_length = kernel, corr_length
        self.lo = np.broadcast_to(np.asarray(lo, dtype=float), grid.shape).copy()
        self.hi = np.broadcast_to(np.asarray(hi, dtype=float), grid.shape).copy()
        for bad, msg in ((self.lo <= 0, "le bas de la bande doit être strictement positif"),
                         (self.hi <= self.lo, "le haut de la bande doit dépasser le bas")):
            if bad.any():
                i = int(np.argmax(bad))
                raise ValueError(f"Paramètre « {name} » : {msg} (bande [{self.lo[i]:.6g} ; "
                                 f"{self.hi[i]:.6g}] en {grid[i]:.6g}).")
        self.mean_m = 0.5 * np.log(self.lo * self.hi)
        self.std_m = 0.25 * np.log(self.hi / self.lo)
        self.L = sqrt_correlation(grid, corr_length, kernel)

    @property
    def size(self):
        return self.grid.size

    def sample_m(self, n, rng):
        return self.mean_m + self.std_m * (rng.standard_normal((n, self.size)) @ self.L.T)


class Prior:
    """Tous les paramètres, bout à bout dans une ligne par membre (ordre du YAML)."""

    def __init__(self, curves):
        self.curves = curves
        self.slices, start = {}, 0
        for c in curves:
            self.slices[c.name] = slice(start, start + c.size)
            start += c.size
        self.size = start                                    # Nm

    def sample_m(self, n, rng):
        """Tirages en espace log, (n, Nm) : les paramètres m que met à jour ES-MDA."""
        return np.hstack([c.sample_m(n, rng) for c in self.curves])

    def split(self, X):
        """(n, Nm) -> {nom: (n, points de la grille)}."""
        return {name: X[:, s] for name, s in self.slices.items()}

    def write_layout(self, path):
        """parametres.txt : où se trouve chaque paramètre dans une ligne de entree_code.npy."""
        lines = ["# nom  grille  premier_indice  nombre_de_valeurs   (indices à partir de 0, ordre du YAML)"]
        lines += [f"{c.name} {c.grid_name} {self.slices[c.name].start} {c.size}" for c in self.curves]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_reference(path, grid):
    """Fichier texte à deux colonnes (abscisse, valeur), interpolé sur la grille."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 2:
        raise ValueError(f"Fichier de référence {path} : 2 colonnes attendues, {data.shape[1]} trouvées.")
    xs, ys = data.T
    if np.any(np.diff(xs) <= 0):
        raise ValueError(f"Fichier de référence {path} : les abscisses doivent être strictement croissantes.")
    if grid[0] < xs[0] or grid[-1] > xs[-1]:
        raise ValueError(f"Fichier de référence {path} : il couvre [{xs[0]:.6g}, {xs[-1]:.6g}], la grille va "
                         f"de {grid[0]:.6g} à {grid[-1]:.6g}. Le fichier doit couvrir toute la grille.")
    return np.interp(grid, xs, ys)
