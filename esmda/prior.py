"""Prior : des paramètres scalaires ou des courbes, chacun avec sa loi.

ES-MDA travaille sur m, gaussien centré réduit (corrélé le long de l'abscisse pour une courbe).
Le code reçoit la valeur physique x, obtenue point par point par anamorphose :

    normale     x = μ + σ m                    95 % des valeurs dans la bande [lo, hi]
    lognormale  x = exp(μ + σ m)               95 % des valeurs dans [lo, hi], toujours > 0
    uniforme    x = lo + (hi - lo) Φ(m)        toutes les valeurs dans [lo, hi] (des bornes)

Pour normale et lognormale, μ est le milieu de la bande et σ sa demi-largeur divisée par
Z95 = 1,96 (en log pour lognormale) : μ ± 1,96σ couvrent exactement 95 %. Φ est la fonction
de répartition de la loi normale.
"""
import warnings

import numpy as np
from scipy.special import ndtr, ndtri

Z95 = float(ndtri(0.975))                            # 1,959964… : P(|m| < Z95) = 95 %

# valeur physique en fonction de m (gaussien centré réduit) et de la bande [lo, hi]
LAWS = {
    "normale":    lambda lo, hi, m: 0.5 * (lo + hi) + (hi - lo) / (2 * Z95) * m,
    "lognormale": lambda lo, hi, m: np.sqrt(lo * hi) * (hi / lo) ** (m / (2 * Z95)),
    "uniforme":   lambda lo, hi, m: lo + (hi - lo) * ndtr(m),
}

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


class Parameter:
    """Un paramètre : scalaire (abscissa None) ou courbe sur une abscisse."""

    def __init__(self, name, law, lo, hi, abscissa=None, kernel=None, corr_length=None, abscissa_name=""):
        self.name, self.law, self.abscissa, self.abscissa_name = name, law, abscissa, abscissa_name
        self.kernel, self.corr_length = kernel, corr_length
        shape = (1,) if abscissa is None else abscissa.shape
        self.lo = np.broadcast_to(np.asarray(lo, dtype=float), shape).copy()
        self.hi = np.broadcast_to(np.asarray(hi, dtype=float), shape).copy()
        checks = [(~(np.isfinite(self.lo) & np.isfinite(self.hi)), "la bande doit être finie"),
                  (self.hi <= self.lo, "le haut de la bande doit dépasser le bas")]
        if law == "lognormale":
            checks.append((self.lo <= 0, "le bas de la bande doit être strictement positif (loi lognormale)"))
        for bad, msg in checks:
            if bad.any():
                i = int(np.argmax(bad))
                where = "" if abscissa is None else f" en {abscissa[i]:.6g}"
                raise ValueError(f"Paramètre « {name} » : {msg} (bande [{self.lo[i]:.6g} ; {self.hi[i]:.6g}]{where}).")
        self.L = np.ones((1, 1)) if abscissa is None else sqrt_correlation(abscissa, corr_length, kernel)

    @property
    def size(self):
        return self.lo.size

    def sample_m(self, n, rng):
        return rng.standard_normal((n, self.size)) @ self.L.T

    def to_physical(self, m):
        return LAWS[self.law](self.lo, self.hi, m)


class Prior:
    """Tous les paramètres, bout à bout dans une ligne de m par membre (ordre du YAML)."""

    def __init__(self, params):
        self.params = params
        self.slices, start = {}, 0
        for p in params:
            self.slices[p.name] = slice(start, start + p.size)
            start += p.size
        self.size = start                                    # Nm

    def sample_m(self, n, rng):
        return np.hstack([p.sample_m(n, rng) for p in self.params])

    def to_physical(self, m):
        """m (n, Nm) -> contenu de parametres.npz : « nom » = valeurs physiques, (n,) pour un
        scalaire, (n, points) pour une courbe ; « nom.abscisse » = abscisse d'une courbe."""
        out = {}
        for p in self.params:
            x = p.to_physical(m[:, self.slices[p.name]])
            if p.abscissa is None:
                out[p.name] = x[:, 0]
            else:
                out[p.name], out[f"{p.name}.abscisse"] = x, p.abscissa
        return out


def load_reference(path, grid):
    """Fichier texte à deux colonnes (abscisse, valeur), interpolé sur la grille."""
    with warnings.catch_warnings():                  # fichier vide : message plus bas
        warnings.simplefilter("ignore", UserWarning)
        try:
            data = np.loadtxt(path, ndmin=2)
        except ValueError as e:
            raise ValueError(f"Fichier de référence {path} : impossible de le lire ({e}).") from None
    if data.size == 0:
        raise ValueError(f"Fichier de référence {path} : aucune valeur.")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Fichier de référence {path} : valeurs manquantes ou invalides (NaN).")
    if data.shape[1] != 2:
        raise ValueError(f"Fichier de référence {path} : 2 colonnes attendues, {data.shape[1]} trouvées.")
    xs, ys = data.T
    if np.any(np.diff(xs) <= 0):
        raise ValueError(f"Fichier de référence {path} : les abscisses doivent être strictement croissantes.")
    if grid[0] < xs[0] or grid[-1] > xs[-1]:
        raise ValueError(f"Fichier de référence {path} : il couvre [{xs[0]:.6g}, {xs[-1]:.6g}], l'abscisse va "
                         f"de {grid[0]:.6g} à {grid[-1]:.6g}. Le fichier doit couvrir toute l'abscisse.")
    return np.interp(grid, xs, ys)
