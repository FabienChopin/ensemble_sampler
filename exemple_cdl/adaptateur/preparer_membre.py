"""Write the input files of ONE member: membre.cdl and source_term.txt.

Usage:
    python3 preparer_membre.py <parametres.npz> <member index> \
        <member folder>

The code reads a netCDF file, made from membre.cdl by
« ncgen -k nc3 -o membre.nc membre.cdl », and a text file of boundary
conditions, source_term.txt. Each parameter of config.yaml (inverted or
fixed, « valeur ») is in parametres.npz under its name, and goes:

  - to a column of source_term.txt, if its name is in SOURCE_COLUMNS;
  - otherwise into the CDL variable of the same name. BASE_CDL, a normal
    case of the code (ncdump cas.nc > default.cdl), gives everything else.

Adding or removing a CDL variable: nothing to change here, only
config.yaml. Adding or removing a column of source_term.txt:
SOURCE_COLUMNS below.

CDL. BASE_CDL comes from ncdump; no UNLIMITED dimension. Every variable
is a scalar or a 1D array, and at most two variables share a dimension:

    dimensions:
            n_conductivity = 5 ;          <- size, rewritten
    variables:
            double conductivity_temperature(n_conductivity) ;
            double conductivity(n_conductivity) ;
            double density ;              <- scalar
    data:
     conductivity_temperature = 300, 425, 550, 675, 800 ;
     conductivity = 1, 1.2, 1.4, 1.6, 1.8 ;
     density = 2000 ;

  - scalar in parametres.npz  -> a scalar of the CDL;
  - curve (« nom.abscisse »)  -> an array of the CDL; its abscissa goes
    into the other variable on its dimension (conductivity_temperature
    for conductivity), and the size of the dimension follows the curve;
  - array without abscissa    -> an array of the CDL alone on its
    dimension, whose size follows the array.
Anything else stops the script: scalar into an array, array into a
scalar, curve alone on its dimension, array without abscissa on a
dimension shared with another variable, name that is neither a CDL
variable nor a column (typo). Values are written as floats.

source_term.txt, separated by commas:

    0.0,1.0,2.0               <- line 1: the times
    0.0,50000.0,10.0          <- one row per time, one column per name of
    0.0,51000.0,10.0             SOURCE_COLUMNS, in that order
    0.0,52000.0,10.0

At least one column must be given; the others are 0. They are curves
of time, all on the same times, otherwise the script stops: nothing is
interpolated, the code receives the values of config.yaml. A fixed
column (« valeur: h.txt ») is therefore written on the times of the
inverted ones. These times also go into the CDL variable SOURCE_TIMES.
"""

import re
import sys
from pathlib import Path

import numpy as np

# ---------------- What depends on the code: to adapt ----------------

BASE_CDL = Path(__file__).resolve().parent / "default.cdl"
SOURCE_TIMES = "time_table"  # CDL variable that receives the source times
# Columns of source_term.txt, in file order.
SOURCE_COLUMNS = ["wall_temperature", "wall_flux", "h"]

# ---------------- CDL ----------------


def read_dimensions(header):
    """Return {variable: its dimension, None for a scalar}.

        double conductivity(n_conductivity) ;   -> "n_conductivity"
        double density ;                        -> None

    Attribute lines (conductivity:units = ...) do not match.
    """
    # Skip the « dimensions: » part.
    variables = header.split("variables:", 1)[1]
    return {
        name: dim or None
        for name, dim in re.findall(
            r"^[ \t]*\w+[ \t]+(\w+)[ \t]*(?:\([ \t]*(\w+)[ \t]*\))?[ \t]*;",
            variables,
            re.M,
        )
    }


def set_values(header, data, var, dim, values):
    """Write values into var, and their count into the size of dim.

    Args:
        header: The CDL before « data: ».
        data: The CDL after « data: ».
        var: Name of the variable.
        dim: Its dimension; None for a scalar.
        values: The new values.

    Returns:
        (header, data), updated.
    """
    # 1. Array: the size of its dimension becomes the number of values.
    if dim is not None:
        # In the header, the number after « dim = » becomes len(values):
        #   « n_conductivity = 5 ; » -> « n_conductivity = 11 ; »
        # \g<1> puts back « n_conductivity = » as it was.
        header = re.sub(
            rf"^([ \t]*{dim}[ \t]*=[ \t]*)\d+",
            rf"\g<1>{len(values)}",
            header,
            count=1,
            flags=re.M,
        )

    # 2. The values themselves, in the data: part.
    text = ", ".join(repr(float(x)) for x in values)
    # Everything between « var = » and the next « ; » (possibly over
    # several lines) becomes the new values:
    #   « conductivity = 1, 1.2, 1.4 ; » -> « conductivity = 2.0, 2.1 ; »
    # n is the number of replacements: 0 if var has no line in data:.
    data, n = re.subn(
        rf"^([ \t]*{var}[ \t]*=)[^;]*;",
        lambda m: f"{m.group(1)} {text} ;",
        data,
        count=1,
        flags=re.M,
    )
    if n != 1:
        sys.exit(f"« {var} » : pas de valeurs dans la partie data: du CDL")
    return header, data


def change_cdl_content(header, data, name, values, abscissa=None):
    """Put one parameter into the CDL variable of the same name (text).

    Args:
        header: The CDL before « data: ».
        data: The CDL after « data: ».
        name: Name of the parameter, and of the variable.
        values: Its values for this member: a number or a 1D array.
        abscissa: Abscissa of a curve; None otherwise.

    Returns:
        (header, data), updated.
    """
    # 1. Find the variable and its dimension in the header; a name that
    #    is not there is a typo in config.yaml.
    dims = read_dimensions(header)
    if name not in dims:
        sys.exit(
            f"« {name} » (config.yaml) : ni une variable du CDL, ni une "
            f"colonne de source_term.txt ({', '.join(SOURCE_COLUMNS)})"
        )
    dim, values = dims[name], np.asarray(values, float)

    # 2. A scalar of config.yaml (density: 2000) goes into a scalar of
    #    the CDL (double density ;), nothing else to do.
    if values.ndim == 0:
        if dim is not None:
            sys.exit(
                f"« {name} » : scalaire dans config.yaml, tableau sur "
                f"« {dim} » dans le CDL"
            )
        return set_values(header, data, name, None, [values])

    # From here, values is an array: the CDL variable must be one too.
    if dim is None:
        sys.exit(
            f"« {name} » : tableau dans config.yaml, scalaire dans le CDL"
        )

    # 3. The other variable on the same dimension, if any. For
    #    conductivity on n_conductivity: [conductivity_temperature].
    #    At most two variables share a dimension: 0 or 1 name here.
    others = [v for v, d in dims.items() if d == dim and v != name]

    # 4a. A curve (values + abscissa): its abscissa goes into the other
    #     variable, and the dimension takes the size of the curve. Both
    #     variables then have that size, so ncgen accepts the file.
    if abscissa is not None:
        if not others:
            sys.exit(
                f"« {name} » : courbe, mais aucune autre variable sur "
                f"« {dim} » pour recevoir son abscisse"
            )
        header, data = set_values(header, data, others[0], dim, abscissa)

    # 4b. An array without abscissa, while the CDL has a second variable
    #     on its dimension (its abscissa): config.yaml must give a curve.
    elif others:
        sys.exit(
            f"« {name} » : tableau sans abscisse dans config.yaml, mais "
            f"« {dim} » porte aussi {others[0]} dans le CDL : donnez une "
            f"courbe (abscisse)"
        )

    # 5. The values themselves (and the size of the dimension).
    return set_values(header, data, name, dim, values)


# ---------------- source_term.txt ----------------


def write_source(p, i, path):
    """Write source_term.txt for member i.

    Args:
        p: Content of parametres.npz.
        i: Index of the member.
        path: The file to write.

    Returns:
        The times of the file.
    """
    # 1. The columns given by config.yaml, in file order: at least one.
    given = [c for c in SOURCE_COLUMNS if c in p]
    if not given:
        sys.exit(
            f"source_term.txt : config.yaml ne donne aucune colonne "
            f"({', '.join(SOURCE_COLUMNS)})"
        )

    # 2. Each one must be a curve of time (it has « nom.abscisse »).
    for c in given:
        if f"{c}.abscisse" not in p:
            sys.exit(f"« {c} » : une courbe du temps est attendue")

    # 3. All on the same times: those of the first one.
    times = p[f"{given[0]}.abscisse"]
    for c in given:
        t = p[f"{c}.abscisse"]
        # 1e-9: same times, up to the rounding of a file or a grid
        if t.shape != times.shape or not np.allclose(t, times, 1e-9, 0):
            sys.exit(
                f"« {c} » : {t.size} temps de {t[0]:g} à {t[-1]:g}, "
                f"« {given[0]} » : {times.size} temps de {times[0]:g} à "
                f"{times[-1]:g} ; les colonnes de source_term.txt doivent "
                f"avoir les mêmes temps"
            )

    # 4. One column per name of SOURCE_COLUMNS: the values of member i,
    #    or 0 if config.yaml does not give it.
    columns = [
        p[c][i] if c in given else np.zeros(times.size)
        for c in SOURCE_COLUMNS
    ]

    # 5. Line 1 the times, then one line per time (transpose: columns
    #    become rows), values separated by commas.
    lines = [times, *np.transpose(columns)]
    path.write_text(
        "".join(",".join(repr(float(v)) for v in row) + "\n" for row in lines),
        encoding="utf-8",
    )
    return times


# ---------------- main ----------------


def main(argv):
    """Write membre.cdl and source_term.txt of one member.

    Args:
        argv: parametres.npz, member index, member folder.
    """
    # 1. Read the arguments and parametres.npz.
    parameters, i, folder = argv[0], int(argv[1]), Path(argv[2])
    with np.load(parameters) as f:
        # {"nom": values, one row per member; "nom.abscisse": abscissa}
        p = dict(f)

    # 2. Start from the base CDL, cut in two: the header (dimensions,
    #    variables) and the data: part, rewritten separately.
    header, data = BASE_CDL.read_text(encoding="utf-8").split("\ndata:", 1)

    # 3. Every parameter that is not a column of source_term.txt goes
    #    into the CDL, with its abscissa if it is a curve. The abscissas
    #    themselves are written along with their curve.
    for name in p:
        if name.endswith(".abscisse") or name in SOURCE_COLUMNS:
            continue
        header, data = change_cdl_content(
            header, data, name, p[name][i], p.get(f"{name}.abscisse")
        )

    # 4. source_term.txt; its times also go into the CDL (time_table).
    times = write_source(p, i, folder / "source_term.txt")
    header, data = change_cdl_content(header, data, SOURCE_TIMES, times)

    # 5. Glue the two parts back together: membre.cdl.
    (folder / "membre.cdl").write_text(
        header + "\ndata:" + data, encoding="utf-8"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
