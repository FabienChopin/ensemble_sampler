"""Prior: scalar parameters or curves, each with its distribution.

ES-MDA works on m, standard Gaussian (correlated along the abscissa for a
curve). The code receives the physical value x, obtained point by point by
anamorphosis:

    normale     x = μ + σ m              95% of the values in the band
                                         [lo, hi]
    lognormale  x = exp(μ + σ m)         95% of the values in [lo, hi],
                                         always > 0
    uniforme    x = lo + (hi - lo) Φ(m)  all the values in [lo, hi]
                                         (bounds)

For normale and lognormale, μ is the middle of the band and σ its half
width divided by Z95 = 1.96 (in log for lognormale): μ ± 1.96σ covers
exactly 95%. Φ is the cumulative distribution function of the standard
normal distribution.
"""

import warnings

import numpy as np
from scipy.special import ndtr, ndtri

Z95 = float(ndtri(0.975))  # 1.959964…: P(|m| < Z95) = 95%

# Physical value as a function of m (standard Gaussian) and of the band
# [lo, hi].
DISTRIBUTIONS = {
    "normale": lambda lo, hi, m: 0.5 * (lo + hi) + (hi - lo) / (2 * Z95) * m,
    "lognormale": lambda lo, hi, m: (
        np.sqrt(lo * hi) * (hi / lo) ** (m / (2 * Z95))
    ),
    "uniforme": lambda lo, hi, m: lo + (hi - lo) * ndtr(m),
}

# Correlation as a function of h = |Δ| / correlation length.
KERNELS = {
    # very smooth
    "gaussien": lambda h: np.exp(-0.5 * h**2),
    # twice differentiable
    "matern52": lambda h: (
        (1 + np.sqrt(5) * h + 5 * h**2 / 3) * np.exp(-np.sqrt(5) * h)
    ),
    # once differentiable
    "matern32": lambda h: (1 + np.sqrt(3) * h) * np.exp(-np.sqrt(3) * h),
    # continuous
    "exponentiel": lambda h: np.exp(-h),
}


def sqrt_correlation(grid, ell, kernel):
    """Return L such that L Lᵀ = C, by eigenvalues.

    Cholesky fails on slightly negative eigenvalues (rounding, frequent
    with the Gaussian kernel); they are set to 0 here.

    Args:
        grid: Abscissa of the curve, (n,).
        ell: Correlation length.
        kernel: Name of the kernel, a key of KERNELS.

    Returns:
        L, (n, n).
    """
    C = KERNELS[kernel](np.abs(grid[:, None] - grid[None, :]) / ell)
    w, V = np.linalg.eigh(C)
    return V * np.sqrt(np.clip(w, 0.0, None))


class Parameter:
    """A parameter: a scalar (abscissa None) or a curve on an abscissa.

    Attributes:
        name: Name in the YAML.
        distribution: Name of the distribution, a key of DISTRIBUTIONS.
        abscissa: Grid of the curve; None for a scalar.
        abscissa_name: Name of the abscissa in the YAML.
        kernel: Name of the correlation kernel (curve only).
        corr_length: Correlation length (curve only).
        lo: Low end of the band, one value per point.
        hi: High end of the band, one value per point.
        L: Square root of the correlation matrix.
    """

    def __init__(
        self,
        name,
        distribution,
        lo,
        hi,
        abscissa=None,
        kernel=None,
        corr_length=None,
        abscissa_name="",
    ):
        """Check the band and compute L."""
        self.name, self.distribution = name, distribution
        self.abscissa, self.abscissa_name = abscissa, abscissa_name
        self.kernel, self.corr_length = kernel, corr_length
        shape = (1,) if abscissa is None else abscissa.shape
        self.lo = np.broadcast_to(np.asarray(lo, dtype=float), shape).copy()
        self.hi = np.broadcast_to(np.asarray(hi, dtype=float), shape).copy()
        checks = [
            (
                ~(np.isfinite(self.lo) & np.isfinite(self.hi)),
                "la bande doit être finie",
            ),
            (self.hi <= self.lo, "le haut de la bande doit dépasser le bas"),
        ]
        if distribution == "lognormale":
            checks.append(
                (
                    self.lo <= 0,
                    "le bas de la bande doit être strictement positif "
                    "(loi lognormale)",
                )
            )
        for bad, msg in checks:
            if bad.any():
                i = int(np.argmax(bad))
                where = "" if abscissa is None else f" en {abscissa[i]:.6g}"
                raise ValueError(
                    f"Paramètre « {name} » : {msg} (bande "
                    f"[{self.lo[i]:.6g} ; {self.hi[i]:.6g}]{where})."
                )
        if abscissa is None:
            self.L = np.ones((1, 1))
        else:
            self.L = sqrt_correlation(abscissa, corr_length, kernel)

    @property
    def size(self):
        """Number of values: 1 for a scalar, number of points of a curve."""
        return self.lo.size

    def sample_m(self, n, rng):
        """Draw n values of m, (n, size)."""
        return rng.standard_normal((n, self.size)) @ self.L.T

    def to_physical(self, m):
        """Convert m to physical values with the parameter's distribution."""
        return DISTRIBUTIONS[self.distribution](self.lo, self.hi, m)


class Prior:
    """All the parameters, end to end in one row of m per member.

    In YAML order. Fixed parameters (« valeur ») are not in m: they go
    unchanged into parametres.npz.

    Attributes:
        params: The Parameters (inverted).
        fixed: {"nom": value, "nom.abscisse": abscissa} of the fixed
            parameters, as for one member: a float for a scalar, an array
            for a curve or an array without abscissa.
        slices: {name: slice of the parameter in a row of m}.
        size: Nm, number of columns of m.
    """

    def __init__(self, params, fixed=None):
        """Place the parameters end to end."""
        self.params, self.fixed = params, fixed or {}
        self.slices, start = {}, 0
        for p in params:
            self.slices[p.name] = slice(start, start + p.size)
            start += p.size
        self.size = start

    def sample_m(self, n, rng):
        """Draw n members of m, (n, Nm)."""
        return np.hstack([p.sample_m(n, rng) for p in self.params])

    def to_physical(self, m):
        """Convert m to the content of parametres.npz.

        Args:
            m: (n, Nm).

        Returns:
            {"nom": physical values, (n,) for a scalar, (n, points) for a
            curve or an array without abscissa; "nom.abscisse": abscissa of
            a curve}. Inverted parameters first, then fixed ones, repeated
            for each member.
        """
        out = {}
        for p in self.params:
            x = p.to_physical(m[:, self.slices[p.name]])
            if p.abscissa is None:
                out[p.name] = x[:, 0]
            else:
                out[p.name], out[f"{p.name}.abscisse"] = x, p.abscissa
        n = m.shape[0]
        for name, v in self.fixed.items():
            if name.endswith(".abscisse"):
                out[name] = v
            else:
                out[name] = np.repeat(np.asarray(v, float)[None], n, axis=0)
        return out


def read_table(path, where):
    """Read a text file of numbers, at least one row.

    Args:
        path: The file.
        where: Start of the error messages.

    Returns:
        The values, (rows, columns).
    """
    with warnings.catch_warnings():  # empty file: message below
        warnings.simplefilter("ignore", UserWarning)
        try:
            data = np.loadtxt(path, ndmin=2)
        except ValueError as e:
            raise ValueError(
                f"{where} : impossible de le lire ({e})."
            ) from None
    if data.size == 0:
        raise ValueError(f"{where} : aucune valeur.")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{where} : valeurs manquantes ou invalides (NaN).")
    return data


def load_reference(path, grid):
    """Read a 2-column text file (abscissa, value), interpolated on grid.

    Args:
        path: The reference file.
        grid: Abscissa of the curve.

    Returns:
        The reference values on grid.
    """
    where = f"Fichier de référence {path}"
    data = read_table(path, where)
    if data.shape[1] != 2:
        raise ValueError(
            f"{where} : 2 colonnes attendues, {data.shape[1]} trouvées."
        )
    xs, ys = data.T
    if np.any(np.diff(xs) <= 0):
        raise ValueError(
            f"{where} : les abscisses doivent être strictement croissantes."
        )
    if grid[0] < xs[0] or grid[-1] > xs[-1]:
        raise ValueError(
            f"{where} : il couvre [{xs[0]:.6g}, {xs[-1]:.6g}], l'abscisse va "
            f"de {grid[0]:.6g} à {grid[-1]:.6g}. Le fichier doit couvrir "
            f"toute l'abscisse."
        )
    return np.interp(grid, xs, ys)
