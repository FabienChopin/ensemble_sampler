"""Measurements, and the predicted data d built from sorties.npz.

Each measured series is a text file with 2 columns (abscissa, value), or 3
columns (abscissa, value, sigma) with « sigma: derniere_colonne »; the
abscissa can be a time or anything else. For each series, the simulation
code provides its computed curve on the abscissa of its choice; the curve
is interpolated at the measurement abscissas. A scalar measurement (a
single value, no abscissa) expects one value per run from the code. The
measurements are never modified. d stacks the series in YAML order.
"""

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass
class Series:
    """A measured series.

    Attributes:
        name: Name of the series in the YAML.
        x: Measurement abscissas; None for a scalar measurement.
        values: Measured values.
        sigma: Standard deviation of the error of each measurement (a
            number is broadcast to all measurements).
    """

    name: str
    x: np.ndarray | None
    values: np.ndarray
    sigma: np.ndarray

    def __post_init__(self):
        """Broadcast sigma to one value per measurement."""
        self.sigma = np.broadcast_to(
            np.asarray(self.sigma, float), self.values.shape
        ).copy()


def load_series(name, path, sigma):
    """Read a measured series, with strictly increasing abscissas.

    Args:
        name: Name of the series.
        path: Text file of the measurements.
        sigma: A number (2-column file: abscissa, value), or None (3
            columns: abscissa, value, sigma).

    Returns:
        The Series.
    """
    with warnings.catch_warnings():  # empty file: message below
        warnings.simplefilter("ignore", UserWarning)
        try:
            data = np.loadtxt(path, ndmin=2)
        except ValueError as e:
            raise ValueError(
                f"Série « {name} » : impossible de lire « {path} » ({e})."
            ) from None
    if data.size == 0:
        raise ValueError(
            f"Série « {name} » : le fichier « {path} » ne contient aucune "
            f"mesure."
        )
    ncol = data.shape[1]
    if sigma is not None and ncol == 3:
        raise ValueError(
            f"Série « {name} » : 3 colonnes dans « {path} ». Si la 3ᵉ est le "
            f"sigma de chaque mesure, écrivez « sigma: derniere_colonne » ; "
            f"sinon, gardez 2 colonnes (abscisse, valeur)."
        )
    if sigma is None and ncol == 2:
        raise ValueError(
            f"Série « {name} » : « sigma: derniere_colonne », mais "
            f"« {path} » n'a que 2 colonnes (abscisse, valeur) : pas de "
            f"colonne sigma."
        )
    if ncol != (2 if sigma is not None else 3):
        expected = (
            "2 colonnes (abscisse, valeur)"
            if sigma is not None
            else "3 colonnes (abscisse, valeur, sigma)"
        )
        raise ValueError(
            f"Série « {name} » : {expected} attendues dans « {path} », "
            f"{ncol} trouvées."
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(
            f"Série « {name} » : valeurs manquantes ou invalides (NaN) dans "
            f"« {path} »."
        )
    x, values = data[:, 0], data[:, 1]
    if np.any(np.diff(x) <= 0):
        raise ValueError(
            f"Série « {name} » : les abscisses doivent être strictement "
            f"croissantes dans « {path} »."
        )
    if sigma is None:
        sigma = data[:, 2]
        if np.any(sigma <= 0):
            i = int(np.argmax(sigma <= 0))
            raise ValueError(
                f"Série « {name} » : sigma doit être > 0 dans « {path} » "
                f"(mesure n° {i + 1}, abscisse {x[i]:g} : "
                f"sigma = {sigma[i]:g})."
            )
    return Series(name, x, values, sigma)


class Observations:
    """All the series, stacked.

    Attributes:
        series: The Series, in YAML order.
        slices: {name: slice of the series in d}.
        size: Nd, number of measurements.
        d_obs: Observed data, (Nd,).
        C_D: Noise covariance (diagonal), (Nd,).
    """

    def __init__(self, series):
        """Stack the series."""
        self.series = series
        self.slices, start = {}, 0
        for s in series:
            self.slices[s.name] = slice(start, start + s.values.size)
            start += s.values.size
        self.size = start
        self.d_obs = np.concatenate([s.values for s in series])
        self.C_D = np.concatenate([s.sigma**2 for s in series])

    def _missing(self, key):
        names = ", ".join(s.name for s in self.series)
        return ValueError(
            f"sorties.npz : « {key} » manquant (séries attendues : {names})."
        )

    def d_from_sorties(self, sorties, ne):
        """Build d, at the measurement abscissas, from sorties.npz.

        Args:
            sorties: {"nom": (Ne, n), "nom.abscisse": (n,)} for a curve;
                {"nom": (Ne,)} without abscissa for a scalar measurement.
            ne: Number of members Ne.

        Returns:
            d, (Ne, Nd).
        """
        blocks = []
        for s in self.series:
            if s.x is None:
                blocks.append(self._scalar(sorties, s, ne))
                continue
            for key in (s.name, f"{s.name}.abscisse"):
                if key not in sorties:
                    raise self._missing(key)
            y = np.asarray(sorties[s.name], dtype=float)
            x = np.asarray(sorties[f"{s.name}.abscisse"], dtype=float)
            where = f"sorties.npz, série « {s.name} »"
            if x.ndim != 1 or x.size == 0 or y.shape != (ne, x.size):
                raise ValueError(
                    f"{where} : valeurs de forme {y.shape}, abscisse de "
                    f"forme {x.shape} ; attendu ({ne}, n) et (n,), n ≥ 1 : "
                    f"une ligne par calcul, un point par abscisse."
                )
            if np.any(np.diff(x) <= 0):
                raise ValueError(
                    f"{where} : l'abscisse doit être strictement croissante."
                )
            if s.x[0] < x[0] or s.x[-1] > x[-1]:
                raise ValueError(
                    f"{where} : la courbe calculée couvre "
                    f"[{x[0]:.6g}, {x[-1]:.6g}], les mesures vont de "
                    f"{s.x[0]:.6g} à {s.x[-1]:.6g}."
                )
            bad = ~np.all(np.isfinite(y), axis=1)
            if bad.any():
                raise ValueError(
                    f"{where} : valeurs NaN ou infinies pour les calculs "
                    f"{np.flatnonzero(bad)[:10].tolist()}."
                )
            blocks.append(np.stack([np.interp(s.x, x, row) for row in y]))
        return np.hstack(blocks)

    def _scalar(self, sorties, s, ne):
        where = f"sorties.npz, série « {s.name} »"
        if s.name not in sorties:
            raise self._missing(s.name)
        if f"{s.name}.abscisse" in sorties:
            raise ValueError(
                f"{where} : mesure scalaire, pas d'abscisse attendue "
                f"(retirez « {s.name}.abscisse »)."
            )
        y = np.asarray(sorties[s.name], dtype=float)
        if y.shape != (ne,):
            raise ValueError(
                f"{where} : valeurs de forme {y.shape} ; attendu ({ne},) : "
                f"une valeur par calcul (mesure scalaire)."
            )
        bad = ~np.isfinite(y)
        if bad.any():
            raise ValueError(
                f"{where} : valeurs NaN ou infinies pour les calculs "
                f"{np.flatnonzero(bad)[:10].tolist()}."
            )
        return y[:, None]

    def misfit(self, d):
        """Return the mean misfit to the measurements, per series.

        In units of sigma: ≈ 1 means fitted to within the noise.

        Args:
            d: Predicted data, (Ne, Nd).

        Returns:
            {series name: mean misfit}.
        """
        r = (d - self.d_obs) / np.sqrt(self.C_D)
        out = {}
        for s in self.series:
            rms = np.sqrt((r[:, self.slices[s.name]] ** 2).mean(1))
            out[s.name] = float(rms.mean())
        return out
