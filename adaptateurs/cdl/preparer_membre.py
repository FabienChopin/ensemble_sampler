"""Write the CDL of ONE member.

It is the base case, in which only the variables named in parametres.npz
(hence in config.yaml) take the values of the member.

Usage:
    python3 preparer_membre.py <parametres.npz> <member index> <base.cdl> \
        <member.cdl>
then, for a code that reads netCDF3:
    ncgen -k nc3 -o membre.nc membre.cdl

The base case is the CDL of a normal case of the code
(ncdump cas.nc > cas_de_base.cdl). Rules:
  - a parameter of config.yaml has the name of the CDL variable it
    replaces;
  - scalar: replaces the value (or all the values of an array, e.g. a
    density per cell becomes uniform);
  - curve: the discretisation of config.yaml replaces that of the base
    case: size of the dimension, abscissa and values. The abscissa is the
    other variable declared on the dimension of the curve: there must be
    exactly one. Units: those of the code;
  - everything else in the base case is copied unchanged.
Numbers are written with all their digits (repr). Expected format: that
of ncdump.
"""

import re
import sys
from pathlib import Path

import numpy as np


def get_dimensions(header, name):
    """Return the dimensions of a variable, from its declaration.

    « double k(n_k) ; » -> ['n_k']; [] for a scalar.

    Args:
        header: The CDL before « data: ».
        name: Name of the variable.

    Returns:
        The list of dimensions, or None if the variable does not exist.
    """
    m = re.search(
        rf"^\s*\w+\s+{re.escape(name)}\s*(?:\(([^)]*)\))?\s*;", header, re.M
    )
    if m is None:
        return None
    return [d.strip() for d in m.group(1).split(",")] if m.group(1) else []


def read_values(data, name):
    """Return the values of the variable name in the data: section."""
    m = re.search(rf"^\s*{re.escape(name)}\s*=(.*?);", data, re.M | re.S)
    if m is None:
        sys.exit(
            f"« {name} » n'a pas de valeurs dans la section data: du cas de "
            f"base"
        )
    return np.array(m.group(1).split(","), float)


def replace_values(data, name, v):
    """Return data where the values of the variable name are v."""
    text = ", ".join(repr(float(x)) for x in v)
    return re.sub(
        rf"^(\s*{re.escape(name)}\s*=).*?;",
        lambda m: f"{m.group(1)} {text} ;",
        data,
        count=1,
        flags=re.M | re.S,
    )


def _find_abscissa(header, name, dims):
    """Return the other variable declared on the dimension of a curve."""
    on_dim = []
    if len(dims) == 1:
        on_dim = re.findall(
            rf"^\s*\w+\s+(\w+)\s*\(\s*{re.escape(dims[0])}\s*\)\s*;",
            header,
            re.M,
        )
    abscissa = [n for n in on_dim if n != name]
    if len(abscissa) != 1:
        sys.exit(
            f"« {name} » : courbe attendue sur une dimension portant une "
            f"seule autre variable (son abscisse) ; trouvé {abscissa}"
        )
    return abscissa[0]


def write_member_cdl(base, p, i):
    """Return the CDL of member i.

    Args:
        base: Text of the base case.
        p: {name: array}, from parametres.npz.
        i: Index of the member.

    Returns:
        The text of the member's CDL.
    """
    header, data = base.split("\ndata:", 1)
    for name in (n for n in p if not n.endswith(".abscisse")):
        dims = get_dimensions(header, name)
        if dims is None:
            sys.exit(
                f"« {name} » (config.yaml) n'est pas une variable du cas de "
                f"base"
            )
        v = np.atleast_1d(p[name][i])
        if f"{name}.abscisse" in p:
            abscissa = _find_abscissa(header, name, dims)
            x = p[f"{name}.abscisse"]
            header, ok = re.subn(
                rf"^(\s*{re.escape(dims[0])}\s*=\s*)\d+",
                rf"\g<1>{x.size}",
                header,
                count=1,
                flags=re.M,
            )
            if not ok:
                sys.exit(
                    f"« {name} » : dimension « {dims[0]} » introuvable ou "
                    f"UNLIMITED"
                )
            data = replace_values(data, abscissa, x)
        else:
            n = read_values(data, name).size
            v = np.full(n, v[0]) if v.size == 1 else v
            if v.size != n:
                sys.exit(
                    f"« {name} » : {v.size} valeurs pour {n} dans le cas de "
                    f"base"
                )
        data = replace_values(data, name, v)
    return header + "\ndata:" + data


if __name__ == "__main__":
    parameters, i = sys.argv[1], int(sys.argv[2])
    base, output = Path(sys.argv[3]), Path(sys.argv[4])
    with np.load(parameters) as f:
        p = dict(f)
    output.write_text(
        write_member_cdl(base.read_text(encoding="utf-8"), p, i),
        encoding="utf-8",
    )
