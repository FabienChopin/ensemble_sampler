"""2D reservoir of dageo's example.

« 2D Reservoir ESMDA example » (examples/basicreservoir.py), with the
simulator and the field generator of dageo 1.1.2 (dageo.Simulator,
dageo.RandomPermeability). Same settings and same draws as the example.
"""

import numpy as np

NX, NY = 30, 25
PERM_MEAN, PERM_MIN, PERM_MAX = 3.0, 0.5, 5.0
NE, DSTD, OX, OY = 100, 0.5, 1, 1
DT = np.zeros(10) + 0.0001
TIMES = np.r_[0, np.cumsum(DT)]


def example():
    """Return the truth, prior, measurements, rng and field generator.

    As the example: rng(1848) -> truth, prior (Ne fields), measurements.
    """
    import dageo

    rng = np.random.default_rng(1848)
    RP = dageo.RandomPermeability(NX, NY, PERM_MEAN, PERM_MIN, PERM_MAX)
    perm_true = RP(1, random=rng)
    perm_prior = RP(NE, random=rng)
    data_true = simulate(perm_true)
    data_obs = rng.normal(data_true, DSTD)
    return perm_true[0], perm_prior, np.ravel(data_obs), rng, RP


def simulate(logperm):
    """Return the pressure at (OX, OY) at TIMES, (n, 11).

    Args:
        logperm: Log-permeability fields, (n, NX, NY).
    """
    import dageo

    return dageo.Simulator(NX, NY)(np.exp(logperm), dt=DT, data=(OX, OY))
