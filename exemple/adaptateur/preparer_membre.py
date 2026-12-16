"""Write the thermo1d input deck of ONE member.

The deck is modele.dat, filled in with the member's values from
parametres.npz.

Usage: python3 preparer_membre.py <parametres.npz> <member index> <deck>

Parameters recognised (by their name in config.yaml), with the default used
when one is absent:

  temperature_surface   curve T_s(t)    default: ramp 300 K -> 1300 K in 36 s
  conductivite*         curves k(T), one layer per parameter, in YAML
                        order           default: 3
  capacite_thermique    scalar rho.c    default: 2e6

Numbers are written with all their digits (repr): no loss of precision.
"""

import sys
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("modele.dat")


def format_table(name, columns):
    """Return a deck table: « NAME n », then n rows of numbers."""
    rows = [
        "  " + "  ".join(repr(float(v)) for v in row) for row in zip(*columns)
    ]
    return "\n".join([f"{name} {len(rows)}", *rows])


def write_deck(p, i):
    """Return the text of the input deck of member i.

    Args:
        p: {name: array}, read from parametres.npz.
        i: Index of the member.

    Returns:
        The deck, from modele.dat with its @NAME@ placeholders replaced.
    """
    if "temperature_surface" in p:
        surface = (
            p["temperature_surface.abscisse"],
            p["temperature_surface"][i],
        )
    else:
        surface = ([0.0, 36.0, 60.0], [300.0, 1300.0, 1300.0])
    layers = [
        n
        for n in p
        if n.startswith("conductivite") and not n.endswith(".abscisse")
    ]
    if layers:
        conductivity = (
            p[f"{layers[0]}.abscisse"],
            *(p[n][i] for n in layers),
        )
    else:
        conductivity = ([0.0, 1e4], [3.0, 3.0])
    if "capacite_thermique" in p:
        capacity = float(p["capacite_thermique"][i])
    else:
        capacity = 2.0e6
    return (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("@CAPACITE@", repr(capacity))
        .replace(
            "@TEMPERATURE_SURFACE@",
            format_table("TEMPERATURE_SURFACE", surface),
        )
        .replace("@CONDUCTIVITE@", format_table("CONDUCTIVITE", conductivity))
    )


if __name__ == "__main__":
    parameters, i, deck = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    with np.load(parameters) as f:
        p = dict(f)
    deck.write_text(write_deck(p, i), encoding="utf-8")
