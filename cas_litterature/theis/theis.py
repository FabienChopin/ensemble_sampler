"""Essai de pompage, solution de Theis : rabattement s(t) = Q / (4π T) · W(u), u = r² S / (4 T t),
W(u) = −Ei(−u). Réglages de l'exemple Examples_book/Test1_WellFunction de genES-MDA
(github.com/ValeriaTodaro/genES-MDA ; Todaro et al., Computers & Geosciences 2022) :
Q = 5e-4 m³/s, r = 15 m, t = 60, 120, …, 7200 s. Écrit d'après la formule, pas copié."""
import numpy as np
from scipy.special import expi

Q, R = 5e-4, 15.0
T_S = np.arange(1, 121) * 60.0
VRAI = {"T": 8e-4, "S": 2e-6}               # Par.txt de l'exemple


def rabattement(T, S, t=T_S):
    T, S = np.atleast_1d(T)[:, None], np.atleast_1d(S)[:, None]
    u = R**2 * S / (4 * T * t)
    return Q / (4 * np.pi * T) * -expi(-u)
