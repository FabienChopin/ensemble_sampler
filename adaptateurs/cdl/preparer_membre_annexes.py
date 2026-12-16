"""Write the input files of ONE member into its folder: membre.cdl, and more.

Usage:
    python3 preparer_membre_annexes.py <parametres.npz> <member index> \
        <base.cdl> <member folder>

Same idea as preparer_membre.py, for a code that also reads files other
than the CDL. Start from the CDL of a normal case of the code
(ncdump cas.nc > base.cdl), for example:

    netcdf cas {
    dimensions:
            n_cond = 3 ;                   <- size of dimension n_cond
    variables:
            double temp_cond(n_cond) ;     <- array on n_cond
                                              (abscissa of conductivity)
            double conductivity(n_cond) ;  <- array on n_cond
                    conductivity:units = "W/m/K" ;
            double epaisseur ;             <- scalar
    data:
     temp_cond = 300, 900, 1500 ;
     conductivity = 3, 3.3, 3.6 ;
     epaisseur = 0.01 ;
    }

and put the values of parametres.npz into it; everything else is copied
unchanged. Each parameter of config.yaml goes:
  - to its function, if its name is a key of ANNEXES (at the bottom);
  - otherwise into the CDL variable of the same name:
      scalar -> the value of the variable (a scalar in the CDL too);
      curve  -> the values into the variable, the abscissa into the other
                variable on the same dimension (temp_cond for
                conductivity), and the size of the dimension updated.

Every CDL variable is a scalar or a 1D array. A name that is neither a CDL
variable nor in ANNEXES stops the script: it catches typos in config.yaml.
"""

import re
import sys
from pathlib import Path

import numpy as np


def read_dimensions(header):
    """Return {variable: dimension}, from the variables: section.

        double conductivity(n_cond) ;   -> "conductivity": "n_cond"
        double epaisseur ;              -> "epaisseur": None

    Attribute lines (conductivity:units = ...) are skipped.
    """
    dimensions = {}
    for line in header.split("variables:")[1].splitlines():
        line = line.strip(" \t;")  # "double conductivity(n_cond)"
        if line and ":" not in line:
            word = line.split()[1]  # "conductivity(n_cond)"
            name, _, dim = word.partition("(")  # "conductivity", "n_cond)"
            dimensions[name] = dim.rstrip(")") or None
    return dimensions


def write_values(header, data, var, values):
    r"""Write values into var, and their count into the size of its dimension.

    The size is always rewritten (at worst, 3 replaces 3). Regular
    expressions: \n end of line, \s* spaces or tabs, \d+ an integer,
    [^;]* everything up to the next « ; » (the values, even over several
    lines).

    Args:
        header: The CDL before « data: ».
        data: The CDL after « data: ».
        var: Name of the variable.
        values: The new values.

    Returns:
        (header, data), updated.
    """
    dimensions = read_dimensions(header)
    if var not in dimensions:
        sys.exit(f"« {var} » : pas une variable du CDL (ni dans ANNEXES)")
    dim = dimensions[var]
    if dim:
        #   "\tn_cond = 5 ;"  ->  "\tn_cond = 3 ;"
        header = re.sub(
            rf"\n\s*{dim} = \d+ ;", f"\n\t{dim} = {len(values)} ;", header
        )
    #   " conductivity = 3, 3.1, 3.3 ;"  ->  " conductivity = <values> ;"
    text = ", ".join(repr(float(x)) for x in values)
    data, n = re.subn(rf"\n {var} = [^;]*;", f"\n {var} = {text} ;", data)
    if n != 1:
        sys.exit(
            f"« {var} » : valeurs introuvables dans la partie data: du CDL"
        )
    return header, data


def find_abscissa(header, var):
    """Return the other variable on the dimension of var.

    temp_cond for conductivity. There must be exactly one.
    """
    dimensions = read_dimensions(header)
    others = [
        v for v, d in dimensions.items() if d == dimensions[var] and v != var
    ]
    if dimensions[var] is None or len(others) != 1:
        sys.exit(
            f"« {var} » : il faut une et une seule autre variable sur sa "
            f"dimension (son abscisse) ; trouvé {others}"
        )
    return others[0]


def write_to_cdl(header, data, name, p, i, folder):
    """Write parameter name into the CDL variable of the same name.

    For a curve, its abscissa goes into the abscissa of that variable.

    Args:
        header: The CDL before « data: ».
        data: The CDL after « data: ».
        name: Name of the parameter.
        p: Content of parametres.npz.
        i: Index of the member.
        folder: Folder of the member (unused here; for ANNEXES).

    Returns:
        (header, data), updated.
    """
    header, data = write_values(header, data, name, np.atleast_1d(p[name][i]))
    if f"{name}.abscisse" in p:
        header, data = write_values(
            header, data, find_abscissa(header, name), p[f"{name}.abscisse"]
        )
    return header, data


# ------------ Annexes: parameters that are not variables of the CDL ------
# Same signature as write_to_cdl(). To add one: write the function, then
# add a line to ANNEXES.


def write_surface_temperature(header, data, name, p, i, folder):
    """Write the curve to source_term.txt, and its times to pas_de_temps.

    source_term.txt: line 1, the times; then one temperature per line.
    """
    t, T = p[f"{name}.abscisse"], p[name][i]
    (folder / "source_term.txt").write_text(
        " ".join(repr(float(x)) for x in t)
        + "\n"
        + "".join(f"{float(x)!r}\n" for x in T)
    )
    return write_values(header, data, "pas_de_temps", t)


ANNEXES = {"temperature_surface": write_surface_temperature}


def main(argv):
    """Write the files of one member.

    Args:
        argv: parametres.npz, member index, base CDL, member folder.
    """
    parameters, i, base, folder = argv[0], int(argv[1]), *map(Path, argv[2:])
    with np.load(parameters) as f:
        # {"nom": values (one row per member), "nom.abscisse": abscissa}
        p = dict(f)
    header, data = base.read_text(encoding="utf-8").split("\ndata:")
    for name in p:
        if not name.endswith(".abscisse"):  # the abscissa goes with its curve
            write = ANNEXES.get(name, write_to_cdl)
            header, data = write(header, data, name, p, i, folder)
    (folder / "membre.cdl").write_text(
        header + "\ndata:" + data, encoding="utf-8"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
