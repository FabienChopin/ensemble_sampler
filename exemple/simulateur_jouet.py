"""Simulateur JOUET : remplace le vrai code de calcul pour essayer `esmda run` sur un PC.

Il joue le rôle de « transformation d'entrée + code de calcul + extracteur » :
  lit   <dossier>/entree_code.npy                     paramètres (Ne, Nm)
        <dossier>/../parametres.txt                 où est chaque paramètre dans une ligne de X
        <dossier>/../positions.txt                  positions des capteurs (m)
        <dossier>/../config.yaml                    grilles de temps et de température
  écrit <dossier>/sorties_code.npy                            (Ne, N séries, points de la grille de temps)

Modèle : conduction de la chaleur 1D dans un mur de 10 mm, température imposée en
surface (y = 0), face arrière isolée, capacité thermique fixe ρc = 2 MJ/(m³·K).

Il accepte n'importe quel nombre de paramètres, quels que soient leurs noms ; seule
compte leur grille :
  grille « temps » (au plus un)   température de surface T_s(t), en K ;
                                  absent : rampe fixe 300 K -> 1300 K ;
  grille « temperature »          conductivité k(T), en W/(m·K), d'une couche du mur.
                                  N paramètres = N couches d'égale épaisseur, la 1re en
                                  surface, dans l'ordre du YAML ; absent : k = 3 partout.
Schéma implicite (toujours stable), vectorisé sur les membres.

Utilisation : python simulateur_jouet.py <dossier>
"""
import sys
from pathlib import Path

import numpy as np
import yaml

EPAISSEUR = 0.010          # m
RHO_C = 2.0e6              # J/(m³·K)
K_DEFAUT = 3.0             # W/(m·K), si aucune conductivité n'est estimée


def read_layout(path):
    """parametres.txt -> liste de (nom, grille, premier_indice, nombre)."""
    layout = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, grid, start, count = line.split()
            layout.append((name, grid, int(start), int(count)))
    return layout


def default_surface(t):
    return 300.0 + 1000.0 * np.clip(t / (0.6 * t[-1]), 0, 1)


def simulate(X, layout, positions, t_grid, T_grid):
    """X (Ne, Nm) -> températures aux capteurs (Ne, N capteurs, len(t_grid))."""
    X = np.atleast_2d(X)
    ne = X.shape[0]
    time_p = [p for p in layout if p[1] == "temps"]
    layers = [p for p in layout if p[1] == "temperature"]
    if len(time_p) > 1:
        sys.exit(f"simulateur jouet : au plus un paramètre sur la grille de temps (température de "
                 f"surface), {len(time_p)} reçus : {', '.join(p[0] for p in time_p)}.")
    positions = np.asarray(positions, dtype=float)
    if positions.min() < 0 or positions.max() > EPAISSEUR:
        sys.exit(f"simulateur jouet : les positions des capteurs doivent être entre 0 et {EPAISSEUR} m.")

    if time_p:
        _, _, a, n = time_p[0]
        surface = X[:, a:a + n]
    else:
        surface = np.broadcast_to(default_surface(t_grid), (ne, t_grid.size))
    if layers:
        K = np.stack([X[:, a:a + n] for _, _, a, n in layers], axis=1)   # (Ne, couches, points de T)
    else:
        K = np.full((ne, 1, T_grid.size), K_DEFAUT)
    n_layers = K.shape[1]

    nz = max(41, 4 * n_layers + 1)                           # au moins 4 mailles par couche
    z = np.linspace(0.0, EPAISSEUR, nz)
    dz = z[1] - z[0]
    face_layer = np.minimum(((z[:-1] + dz / 2) / EPAISSEUR * n_layers).astype(int), n_layers - 1)
    rows = np.arange(ne)[:, None]

    def conductivity(T_face):                                # k de chaque face, interpolé en T
        Tc = np.clip(T_face, T_grid[0], T_grid[-1])
        i = np.clip(np.searchsorted(T_grid, Tc) - 1, 0, T_grid.size - 2)
        w = (Tc - T_grid[i]) / (T_grid[i + 1] - T_grid[i])
        return (1 - w) * K[rows, face_layer[None, :], i] + w * K[rows, face_layer[None, :], i + 1]

    T = np.repeat(surface[:, :1], nz, axis=1).astype(float)  # mur à l'équilibre avec la surface
    out = np.empty((ne, positions.size, t_grid.size))
    out[:, :, 0] = _at(T, z, positions)
    for j in range(1, t_grid.size):
        dt = t_grid[j] - t_grid[j - 1]
        r = conductivity(0.5 * (T[:, 1:] + T[:, :-1])) * dt / (RHO_C * dz**2)   # k au pas précédent
        lower = np.zeros((ne, nz)); diag = np.ones((ne, nz)); upper = np.zeros((ne, nz))
        rhs = T.copy()
        diag[:, 1:-1] += r[:, :-1] + r[:, 1:]
        lower[:, 1:-1] = -r[:, :-1]
        upper[:, 1:-1] = -r[:, 1:]
        diag[:, -1] += 2 * r[:, -1]                          # face arrière isolée (demi-maille)
        lower[:, -1] = -2 * r[:, -1]
        rhs[:, 0] = surface[:, j]                            # surface imposée
        T = _thomas(lower, diag, upper, rhs)
        out[:, :, j] = _at(T, z, positions)
    return out


def _thomas(a, b, c, d):
    """Résout les systèmes tridiagonaux (un par membre) ; a, b, c, d : (Ne, n)."""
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


def grids_from_yaml(path):
    g = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["grilles"]
    t = np.linspace(0.0, g["temps"]["fin"], g["temps"]["points"])
    T = np.linspace(g["temperature"]["min"], g["temperature"]["max"], g["temperature"]["points"])
    return t, T


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    X = np.load(folder / "entree_code.npy")
    layout = read_layout(folder.parent / "parametres.txt")
    positions = np.atleast_1d(np.loadtxt(folder.parent / "positions.txt"))
    t_grid, T_grid = grids_from_yaml(folder.parent / "config.yaml")
    np.save(folder / "sorties_code.tmp.npy", simulate(X, layout, positions, t_grid, T_grid))
    (folder / "sorties_code.tmp.npy").replace(folder / "sorties_code.npy")      # sorties_code.npy n'existe que s'il est complet
    print(f"  [simulateur jouet] {X.shape[0]} membres, {len(layout)} paramètre(s) -> {folder / 'sorties_code.npy'}")
