"""Réservoir 2D de l'exemple « 2D Reservoir ESMDA example » de dageo (examples/basicreservoir.py),
avec le simulateur et le générateur de champs de dageo 1.1.2 (dageo.Simulator,
dageo.RandomPermeability). Mêmes réglages et mêmes tirages que l'exemple.
"""
import numpy as np

NX, NY = 30, 25
PERM_MEAN, PERM_MIN, PERM_MAX = 3.0, 0.5, 5.0
NE, DSTD, OX, OY = 100, 0.5, 1, 1
DT = np.zeros(10) + 0.0001
TEMPS = np.r_[0, np.cumsum(DT)]


def exemple():
    """Comme l'exemple : rng(1848) -> vérité, prior (Ne champs), mesures. Renvoie aussi rng."""
    import dageo
    rng = np.random.default_rng(1848)
    RP = dageo.RandomPermeability(NX, NY, PERM_MEAN, PERM_MIN, PERM_MAX)
    perm_true = RP(1, random=rng)
    perm_prior = RP(NE, random=rng)
    data_true = simuler(perm_true)
    data_obs = rng.normal(data_true, DSTD)
    return perm_true[0], perm_prior, np.ravel(data_obs), rng, RP


def simuler(logperm):
    """logperm (n, NX, NY) -> pression en (OX, OY) aux instants TEMPS, (n, 11)."""
    import dageo
    return dageo.Simulator(NX, NY)(np.exp(logperm), dt=DT, data=(OX, OY))
