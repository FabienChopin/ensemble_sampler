"""Rassemble les sondes.csv de tous les membres dans sorties.npz, pour esmda.

Utilisation : python3 concatener.py <dossier de l'itération> <nombre de membres>

Chaque colonne de sondes.csv (sauf « temps ») devient la série du même nom, de forme
(membres, pas de temps), avec « nom.abscisse » = la colonne temps.
"""
import sys
from pathlib import Path

import numpy as np


def lire_sondes(chemin):
    with open(chemin, encoding="utf-8") as f:
        noms = f.readline().strip().split(";")
    return noms, np.loadtxt(chemin, delimiter=";", skiprows=1, ndmin=2)


if __name__ == "__main__":
    dossier, membres = Path(sys.argv[1]), int(sys.argv[2])
    tables = [lire_sondes(dossier / "membres" / f"membre_{i:04d}" / "sondes.csv") for i in range(membres)]
    noms, premier = tables[0]
    sorties = {nom: np.stack([t[:, j] for _, t in tables]) for j, nom in enumerate(noms) if j > 0}
    sorties.update({f"{nom}.abscisse": premier[:, 0] for nom in noms[1:]})
    np.savez(dossier / "sorties.npz", **sorties)
    print(f"  [concatener] {membres} membres -> {dossier / 'sorties.npz'}")
