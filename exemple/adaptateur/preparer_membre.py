"""Écrit le jeu de données thermo1d d'UN membre, à partir de parametres.npz et de modele.dat.

Utilisation : python3 preparer_membre.py <parametres.npz> <indice du membre> <jeu de données à écrire>

Paramètres reconnus (par leur nom dans config.yaml) ; absents, une valeur par défaut :
  temperature_surface   courbe T_s(t)                 défaut : rampe 300 K -> 1300 K en 36 s
  conductivite*         courbes k(T), une couche par paramètre, dans l'ordre du YAML   défaut : 3
  capacite_thermique    scalaire rho.c                défaut : 2e6
Les nombres sont écrits avec tous leurs chiffres (repr) : aucune perte de précision.
"""
import sys
from pathlib import Path

import numpy as np

MODELE = Path(__file__).with_name("modele.dat")


def table(nom, colonnes):
    lignes = ["  " + "  ".join(repr(float(v)) for v in ligne) for ligne in zip(*colonnes)]
    return "\n".join([f"{nom} {len(lignes)}", *lignes])


def jeu_de_donnees(p, i):
    """p : {nom: tableau} lu dans parametres.npz ; i : indice du membre -> texte du jeu de données."""
    if "temperature_surface" in p:
        surface = (p["temperature_surface.abscisse"], p["temperature_surface"][i])
    else:
        surface = ([0.0, 36.0, 60.0], [300.0, 1300.0, 1300.0])
    couches = [n for n in p if n.startswith("conductivite") and not n.endswith(".abscisse")]
    if couches:
        conductivite = (p[f"{couches[0]}.abscisse"], *(p[n][i] for n in couches))
    else:
        conductivite = ([0.0, 1e4], [3.0, 3.0])
    capacite = float(p["capacite_thermique"][i]) if "capacite_thermique" in p else 2.0e6
    return (MODELE.read_text(encoding="utf-8")
            .replace("@CAPACITE@", repr(capacite))
            .replace("@TEMPERATURE_SURFACE@", table("TEMPERATURE_SURFACE", surface))
            .replace("@CONDUCTIVITE@", table("CONDUCTIVITE", conductivite)))


if __name__ == "__main__":
    parametres, i, sortie = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    with np.load(parametres) as f:
        p = dict(f)
    sortie.write_text(jeu_de_donnees(p, i), encoding="utf-8")
