"""Subsidence above a disc-shaped reservoir (Geertsma 1973).

As implemented by dageo (dageo/geertsma.py, class Geertsma, method
_disc_solution; Apache-2.0 licence, github.com/tuda-geo/dageo). Formula
copied without the torch dependency of the original module, and vectorised
over the runs. Problem: example examples/geertsma_parameter_estimation.py.
"""

import numpy as np

P0, P_DROP = 20.0e6, 5.0e6
P_FIELD = P0 - P_DROP  # uniform pressure in the reservoir
TRUTH = {
    "profondeur": 2000.0,
    "rayon": 1000.0,
    "epaisseur": 50.0,
    "cm": 1.0e-9,
    "nu": 0.25,
}
BOUNDS = {
    "profondeur": (1500.0, 2500.0),
    "rayon": (500.0, 1500.0),
    "epaisseur": (20.0, 100.0),
    "cm": (0.5e-9, 2.0e-9),
    "nu": (0.15, 0.35),
}
NOBS, OBS_RANGE, DSTD = 21, 3000.0, 0.0005

_x = np.linspace(-OBS_RANGE, OBS_RANGE, NOBS)
X_GRID, Y_GRID = np.meshgrid(_x, _x)
# (441, 2), order of the example
POINTS = np.column_stack((X_GRID.flatten(), Y_GRID.flatten()))


def subsidence(profondeur, rayon, epaisseur, cm, nu):
    """Return the subsidence (n, 441) in m, for arguments of shape (n,).

    Same formula as dageo, r = 0 included. Argument names are the parameter
    names of config.yaml (depth, radius, thickness, compressibility,
    Poisson's ratio).
    """
    depth, radius, thickness, cm, nu = [
        np.atleast_1d(np.asarray(v, dtype=float))[:, None]
        for v in (profondeur, rayon, epaisseur, cm, nu)
    ]
    r2 = (POINTS**2).sum(1)[None, :]
    compaction = cm * (P_FIELD - P0) * np.pi * radius**2 * thickness
    return (
        compaction
        * (3 - 4 * nu)
        * depth
        / (2 * np.pi)
        * (
            (r2 + depth**2) ** -1.5
            - (r2 + depth**2 + radius**2) ** -1.5
        )
    )


def measurements():
    """Return the measurements and the rng, as in the example.

    rng(4242), first draw = measurement noise.
    """
    rng = np.random.default_rng(4242)
    truth = subsidence(**TRUTH)[0]
    return truth + rng.normal(0, DSTD, size=truth.shape), rng
