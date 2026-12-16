"""Gather the champ.csv of all the members into sorties.npz, for esmda.

Usage: python3 collecter.py <iteration folder> <number of members>

The code writes a temperature field (champ.csv: line 1 the positions of
the nodes, then one row per time: time, temperature at each node). Each
sensor of SONDES is a measured series of config.yaml: its temperature is
the field interpolated linearly at its position, at every time.
"""

import sys
from pathlib import Path

import numpy as np

# Measured series of config.yaml: position of the sensor in the wall (m).
SONDES = {
    "thermocouple_surface": 0.0,
    "thermocouple_2mm": 0.002,
    "thermocouple_5mm": 0.005,
    "thermocouple_10mm": 0.010,
}


def read_field(path):
    """Read a champ.csv file.

    Returns:
        (positions of the nodes, times, field (times, nodes)).
    """
    with open(path, encoding="utf-8") as f:
        x = np.array(f.readline().split(","), float)
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return x, rows[:, 0], rows[:, 1:]


def read_sensors(path):
    """Return {series: temperatures at each time}, and the times.

    Args:
        path: A champ.csv file.

    Returns:
        ({name: (times,)}, times).
    """
    x, t, field = read_field(path)
    for name, position in SONDES.items():
        if not x[0] <= position <= x[-1]:
            sys.exit(
                f"Sonde « {name} » en {position} m : hors du maillage "
                f"[{x[0]} ; {x[-1]}] m ({path})"
            )
    return {
        name: np.array([np.interp(position, x, T) for T in field])
        for name, position in SONDES.items()
    }, t


if __name__ == "__main__":
    folder, members = Path(sys.argv[1]), int(sys.argv[2])
    runs = [
        read_sensors(folder / "membres" / f"membre_{i:04d}" / "champ.csv")
        for i in range(members)
    ]
    t = runs[0][1]
    if any(r[1].shape != t.shape or (r[1] != t).any() for r in runs):
        sys.exit("Les membres n'ont pas tous les mêmes temps de sortie")
    sorties = {name: np.stack([r[0][name] for r in runs]) for name in SONDES}
    sorties.update({f"{name}.abscisse": t for name in SONDES})
    np.savez(folder / "sorties.npz", **sorties)
    print(f"  [collecter] {members} membres -> {folder / 'sorties.npz'}")
