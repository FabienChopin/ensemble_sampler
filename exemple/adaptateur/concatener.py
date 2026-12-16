"""Gather the sondes.csv of all the members into sorties.npz, for esmda.

Usage: python3 concatener.py <iteration folder> <number of members>

Each column of sondes.csv (except « temps ») becomes the series of the same
name, of shape (members, time steps), with "nom.abscisse" = the time column.
"""

import sys
from pathlib import Path

import numpy as np


def read_probes(path):
    """Read a sondes.csv file.

    Args:
        path: The file: a header « temps;name;… », then rows of numbers.

    Returns:
        (column names, array of values).
    """
    with open(path, encoding="utf-8") as f:
        names = f.readline().strip().split(";")
    return names, np.loadtxt(path, delimiter=";", skiprows=1, ndmin=2)


if __name__ == "__main__":
    folder, members = Path(sys.argv[1]), int(sys.argv[2])
    tables = [
        read_probes(folder / "membres" / f"membre_{i:04d}" / "sondes.csv")
        for i in range(members)
    ]
    names, first = tables[0]
    sorties = {
        name: np.stack([t[:, j] for _, t in tables])
        for j, name in enumerate(names)
        if j > 0
    }
    sorties.update({f"{name}.abscisse": first[:, 0] for name in names[1:]})
    np.savez(folder / "sorties.npz", **sorties)
    print(f"  [concatener] {members} membres -> {folder / 'sorties.npz'}")
