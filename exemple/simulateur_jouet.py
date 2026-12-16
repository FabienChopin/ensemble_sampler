"""TOY simulator: stands in for the real code, to try `esmda run` on a PC.

It is also a model ADAPTER: the only thing it shares with esmda is names
(those of the YAML), in two files:

  reads  <folder>/parametres.npz   "nom": values, one row per run;
                                   "nom.abscisse": abscissa
  writes <folder>/sorties.npz      "série": computed curve (Ne, n);
                                   "série.abscisse": its times

Everything else is its own business: sensor positions, time grid, physics.

Model: 1D heat conduction in a 10 mm wall, temperature imposed at the
surface (y = 0), insulated back face. Parameters recognised (by name):

  temperature_surface   curve T_s(t), in K; absent: ramp 300 K -> 1300 K
  conductivite*         curves k(T), in W/(m·K): one layer of the wall per
                        parameter whose name starts with « conductivite »,
                        the first at the surface, in YAML order; absent:
                        k = 3 everywhere
  capacite_thermique    scalar ρc, in J/(m³·K); absent: 2e6

Implicit scheme (always stable), vectorised over the runs.

Usage: python simulateur_jouet.py <folder>
"""

import sys
from pathlib import Path

import numpy as np

THICKNESS = 0.010  # m
TIMES = np.linspace(0.0, 60.0, 601)  # s: the time grid of the simulator
SENSORS = {  # measured series -> position (m)
    "temperature_de_surface": 0.0,
    "thermocouple_1": 0.0025,
    "thermocouple_2": 0.005,
    "thermocouple_arriere": 0.010,
}
DEFAULTS = {"capacite_thermique": 2.0e6, "conductivite": 3.0}


def simulate(p, ne):
    """Run the model for all the members.

    Args:
        p: {name: values}, like parametres.npz.
        ne: Number of members.

    Returns:
        {series: (Ne, len(TIMES)), "series.abscisse": TIMES}, like
        sorties.npz.
    """
    if "temperature_surface" in p:
        surface = np.stack(
            [
                np.interp(TIMES, p["temperature_surface.abscisse"], row)
                for row in p["temperature_surface"]
            ]
        )
    else:  # same default as adaptateur/preparer_membre.py
        ramp = np.interp(TIMES, [0.0, 36.0, 60.0], [300.0, 1300.0, 1300.0])
        surface = np.broadcast_to(ramp, (ne, TIMES.size))
    layers = [
        n
        for n in p
        if n.startswith("conductivite") and not n.endswith(".abscisse")
    ]
    if layers:
        T_grid = p[f"{layers[0]}.abscisse"]
        # (Ne, layers, points of T)
        K = np.stack([p[n] for n in layers], axis=1)
    else:
        T_grid = np.array([0.0, 1e4])
        K = np.full((ne, 1, 2), DEFAULTS["conductivite"])
    rho_c = np.broadcast_to(
        p.get("capacite_thermique", DEFAULTS["capacite_thermique"]), (ne,)
    )
    positions = np.array(list(SENSORS.values()))
    out = conduction(surface, T_grid, K, rho_c, TIMES, positions, THICKNESS)
    sorties = {name: out[:, k] for k, name in enumerate(SENSORS)}
    sorties.update({f"{name}.abscisse": TIMES for name in SENSORS})
    return sorties


def conduction(surface, T_grid, K, rho_c, times, positions, thickness):
    """Compute Ne runs at once (also used by code_jouet/thermo1d).

    Args:
        surface: Surface temperature on times, (Ne, nt).
        T_grid: Temperatures where k is given, (nT,).
        K: Conductivity of each layer, (Ne, layers, nT).
        rho_c: Heat capacity, (Ne,).
        times: Time grid, (nt,).
        positions: Sensor positions, (sensors,).
        thickness: Wall thickness.

    Returns:
        Temperatures at the sensors, (Ne, sensors, nt).
    """
    ne, n_layers = K.shape[0], K.shape[1]
    rho_c = np.asarray(rho_c, dtype=float)[:, None]

    nz = max(41, 4 * n_layers + 1)  # at least 4 cells per layer
    z = np.linspace(0.0, thickness, nz)
    dz = z[1] - z[0]
    face_layer = np.minimum(
        ((z[:-1] + dz / 2) / thickness * n_layers).astype(int), n_layers - 1
    )
    rows = np.arange(ne)[:, None]

    def conductivity(T_face):
        """Return k of each face, interpolated in T."""
        Tc = np.clip(T_face, T_grid[0], T_grid[-1])
        i = np.clip(np.searchsorted(T_grid, Tc) - 1, 0, T_grid.size - 2)
        w = (Tc - T_grid[i]) / (T_grid[i + 1] - T_grid[i])
        return (1 - w) * K[rows, face_layer[None, :], i] + w * K[
            rows, face_layer[None, :], i + 1
        ]

    # Wall in equilibrium with the surface.
    T = np.repeat(surface[:, :1], nz, axis=1).astype(float)
    out = np.empty((ne, positions.size, times.size))
    out[:, :, 0] = _at(T, z, positions)
    for j in range(1, times.size):
        r = (
            conductivity(0.5 * (T[:, 1:] + T[:, :-1]))
            * (times[j] - times[j - 1])
            / (rho_c * dz**2)
        )
        lower = np.zeros((ne, nz))
        diag = np.ones((ne, nz))
        upper = np.zeros((ne, nz))
        rhs = T.copy()
        diag[:, 1:-1] += r[:, :-1] + r[:, 1:]
        lower[:, 1:-1] = -r[:, :-1]
        upper[:, 1:-1] = -r[:, 1:]
        diag[:, -1] += 2 * r[:, -1]  # insulated back face (half cell)
        lower[:, -1] = -2 * r[:, -1]
        rhs[:, 0] = surface[:, j]  # imposed surface
        T = _thomas(lower, diag, upper, rhs)
        out[:, :, j] = _at(T, z, positions)
    return out


def _thomas(a, b, c, d):
    """Solve the tridiagonal systems (one per run); a, b, c, d: (Ne, n)."""
    n = b.shape[1]
    cp = np.empty_like(b)
    dp = np.empty_like(b)
    cp[:, 0] = c[:, 0] / b[:, 0]
    dp[:, 0] = d[:, 0] / b[:, 0]
    for i in range(1, n):
        m = b[:, i] - a[:, i] * cp[:, i - 1]
        cp[:, i] = c[:, i] / m
        dp[:, i] = (d[:, i] - a[:, i] * dp[:, i - 1]) / m
    x = np.empty_like(b)
    x[:, -1] = dp[:, -1]
    for i in range(n - 2, -1, -1):
        x[:, i] = dp[:, i] - cp[:, i] * x[:, i + 1]
    return x


def _at(T, z, positions):
    """Interpolate the profile T (Ne, nz) linearly at the sensor positions."""
    i = np.clip(np.searchsorted(z, positions) - 1, 0, z.size - 2)
    w = (positions - z[i]) / (z[i + 1] - z[i])
    return (1 - w) * T[:, i] + w * T[:, i + 1]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with np.load(folder / "parametres.npz") as f:
        p = dict(f)
    ne = len(next(v for k, v in p.items() if not k.endswith(".abscisse")))
    np.savez(folder / "sorties.npz", **simulate(p, ne))
    print(f"  [simulateur jouet] {ne} calculs -> {folder / 'sorties.npz'}")
