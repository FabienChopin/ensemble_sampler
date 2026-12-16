"""Pumping test, Theis solution.

Drawdown s(t) = Q / (4π T) · W(u), u = r² S / (4 T t), W(u) = −Ei(−u).
Settings of the example Examples_book/Test1_WellFunction of genES-MDA
(github.com/ValeriaTodaro/genES-MDA; Todaro et al., Computers & Geosciences
2022): Q = 5e-4 m³/s, r = 15 m, t = 60, 120, …, 7200 s. Written from the
formula, not copied.
"""

import numpy as np
from scipy.special import expi

Q, R = 5e-4, 15.0
T_S = np.arange(1, 121) * 60.0
TRUTH = {"T": 8e-4, "S": 2e-6}  # Par.txt of the example


def drawdown(T, S, t=T_S):
    """Return the drawdown, (n, len(t)), for T and S of shape (n,)."""
    T, S = np.atleast_1d(T)[:, None], np.atleast_1d(S)[:, None]
    u = R**2 * S / (4 * T * t)
    return Q / (4 * np.pi * T) * -expi(-u)
