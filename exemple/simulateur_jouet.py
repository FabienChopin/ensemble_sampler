"""Simulateur JOUET : remplace le vrai code de calcul pour essayer `esmda run` sur un PC.

C'est aussi un modèle d'ADAPTATEUR : la seule chose qu'il partage avec esmda, ce sont
des noms (ceux du YAML), dans deux fichiers :
  lit   <dossier>/parametres.npz   « nom » : valeurs, une ligne par calcul ; « nom.abscisse » : abscisse
  écrit <dossier>/sorties.npz      « série » : courbe calculée (Ne, n) ; « série.abscisse » : ses instants

Tout le reste le regarde, lui seul : positions des capteurs, grille de temps, physique.

Modèle : conduction de la chaleur 1D dans un mur de 10 mm, température imposée en
surface (y = 0), face arrière isolée. Paramètres reconnus (par leur nom) :
  temperature_surface        courbe T_s(t), en K ; absente : rampe 300 K -> 1300 K
  conductivite*              courbes k(T), en W/(m·K) : une couche du mur par paramètre dont
                             le nom commence par « conductivite », la 1re en surface, dans
                             l'ordre du YAML ; absentes : k = 3 partout
  capacite_thermique         scalaire ρc, en J/(m³·K) ; absent : 2e6
Schéma implicite (toujours stable), vectorisé sur les calculs.

Utilisation : python simulateur_jouet.py <dossier>
"""
import sys
from pathlib import Path

import numpy as np

EPAISSEUR = 0.010                                   # m
TEMPS = np.linspace(0.0, 60.0, 601)                 # s : la grille de temps du simulateur
CAPTEURS = {                                        # série mesurée -> position (m)
    "temperature_de_surface": 0.0,
    "thermocouple_1": 0.0025,
    "thermocouple_2": 0.005,
    "thermocouple_arriere": 0.010,
}
DEFAUTS = {"capacite_thermique": 2.0e6, "conductivite": 3.0}


def simulate(p, ne):
    """p : {nom: valeurs} (comme parametres.npz) -> {série: (Ne, len(TEMPS))}, plus les abscisses."""
    if "temperature_surface" in p:
        surface = np.stack([np.interp(TEMPS, p["temperature_surface.abscisse"], row)
                            for row in p["temperature_surface"]])
    else:
        surface = np.broadcast_to(np.interp(TEMPS, [0.0, 36.0, 60.0], [300.0, 1300.0, 1300.0]),  # comme
                                  (ne, TEMPS.size))                       # preparer_membre.py
    layers = [n for n in p if n.startswith("conductivite") and not n.endswith(".abscisse")]
    if layers:
        T_grid = p[f"{layers[0]}.abscisse"]
        K = np.stack([p[n] for n in layers], axis=1)                     # (Ne, couches, points de T)
    else:
        T_grid, K = np.array([0.0, 1e4]), np.full((ne, 1, 2), DEFAUTS["conductivite"])
    rho_c = np.broadcast_to(p.get("capacite_thermique", DEFAUTS["capacite_thermique"]), (ne,))
    out = conduction(surface, T_grid, K, rho_c, TEMPS, np.array(list(CAPTEURS.values())), EPAISSEUR)
    sorties = {name: out[:, k] for k, name in enumerate(CAPTEURS)}
    sorties.update({f"{name}.abscisse": TEMPS for name in CAPTEURS})
    return sorties


def conduction(surface, T_grid, K, rho_c, temps, positions, epaisseur):
    """Le calcul lui-même, pour Ne calculs à la fois (aussi utilisé par code_jouet/thermo1d).

    surface (Ne, nt) sur temps ; K (Ne, couches, len(T_grid)) ; rho_c (Ne,) -> (Ne, capteurs, nt).
    """
    ne, n_layers = K.shape[0], K.shape[1]
    rho_c = np.asarray(rho_c, dtype=float)[:, None]

    nz = max(41, 4 * n_layers + 1)                                       # au moins 4 mailles par couche
    z = np.linspace(0.0, epaisseur, nz)
    dz = z[1] - z[0]
    face_layer = np.minimum(((z[:-1] + dz / 2) / epaisseur * n_layers).astype(int), n_layers - 1)
    rows = np.arange(ne)[:, None]

    def conductivity(T_face):                                            # k de chaque face, interpolé en T
        Tc = np.clip(T_face, T_grid[0], T_grid[-1])
        i = np.clip(np.searchsorted(T_grid, Tc) - 1, 0, T_grid.size - 2)
        w = (Tc - T_grid[i]) / (T_grid[i + 1] - T_grid[i])
        return (1 - w) * K[rows, face_layer[None, :], i] + w * K[rows, face_layer[None, :], i + 1]

    T = np.repeat(surface[:, :1], nz, axis=1).astype(float)              # mur à l'équilibre avec la surface
    out = np.empty((ne, positions.size, temps.size))
    out[:, :, 0] = _at(T, z, positions)
    for j in range(1, temps.size):
        r = conductivity(0.5 * (T[:, 1:] + T[:, :-1])) * (temps[j] - temps[j - 1]) / (rho_c * dz**2)
        lower = np.zeros((ne, nz)); diag = np.ones((ne, nz)); upper = np.zeros((ne, nz))
        rhs = T.copy()
        diag[:, 1:-1] += r[:, :-1] + r[:, 1:]
        lower[:, 1:-1] = -r[:, :-1]
        upper[:, 1:-1] = -r[:, 1:]
        diag[:, -1] += 2 * r[:, -1]                                      # face arrière isolée (demi-maille)
        lower[:, -1] = -2 * r[:, -1]
        rhs[:, 0] = surface[:, j]                                        # surface imposée
        T = _thomas(lower, diag, upper, rhs)
        out[:, :, j] = _at(T, z, positions)
    return out


def _thomas(a, b, c, d):
    """Résout les systèmes tridiagonaux (un par calcul) ; a, b, c, d : (Ne, n)."""
    n = b.shape[1]
    cp = np.empty_like(b); dp = np.empty_like(b)
    cp[:, 0] = c[:, 0] / b[:, 0]; dp[:, 0] = d[:, 0] / b[:, 0]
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
    """Interpolation linéaire du profil T (Ne, nz) aux positions des capteurs."""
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
