"""Template adapter between esmda and a code with a placeholder input file.

    python adaptateur.py preparer   <folder>
        parametres.npz -> <folder>/cas_XXX/<input file>
    python adaptateur.py rassembler <folder>
        <folder>/cas_XXX/<results> -> <folder>/sorties.npz

In between, the cases are run (cluster submission or local loop) by
calcul.yaml. Only the three « TO ADAPT » sections depend on the code.
"""

import re
import sys
from pathlib import Path

import numpy as np

# ---------------- TO ADAPT (1): input file of the code ----------------
# Input file with placeholders.
TEMPLATE = Path(__file__).with_name("gabarit_donnees.txt")
# Name expected by the code in each case.
INPUT_FILE = "donnees.txt"


def placeholders(p, i):
    """Return {placeholder: text} for case i.

    Args:
        p: Content of parametres.npz.
        i: Index of the case.
    """

    def as_list(v):
        return " ".join(f"{x:.10g}" for x in np.atleast_1d(v))

    return {
        # "@ABS0@": as_list(p["conductivite.abscisse"]),
        # "@ORD0@": as_list(p["conductivite"][i]),
        # "@H@":    as_list(p["coefficient_echange"][i]),
    }


# ---------------- TO ADAPT (2): reading the results of a case -------------
def read_case(case_dir):
    """Return {series: (abscissas, values)} for one case.

    Names are those of the « sorties » section of the YAML.
    """
    # Example: one file « time T1 T2 T3 » per case.
    # t, *T = np.loadtxt(case_dir / "resultats.txt", unpack=True)
    # return {"thermocouple_1": (t, T[0]), "thermocouple_2": (t, T[1]),
    #         "thermocouple_3": (t, T[2])}
    raise NotImplementedError(
        "read_case : à adapter au format de sortie du code"
    )


# ---------------- TO ADAPT (3): name of the case folders ----------------
def case_dir(folder, i):
    """Return the folder of case i."""
    return folder / f"cas_{i:03d}"


# ---------------- generic: do not modify ----------------
def prepare(folder):
    """Write the input file of every case from parametres.npz."""
    with np.load(folder / "parametres.npz") as f:
        p = dict(f)
    ne = len(next(v for k, v in p.items() if not k.endswith(".abscisse")))
    template = TEMPLATE.read_text(encoding="utf-8")
    forgotten = set(re.findall(r"@\w+@", template)) - set(placeholders(p, 0))
    if forgotten:
        sys.exit(
            f"adaptateur : placeholders du gabarit sans valeur : "
            f"{', '.join(sorted(forgotten))}"
        )
    for i in range(ne):
        text = template
        # Longest first, so that @AB@ does not eat into @ABC@.
        for key, value in sorted(
            placeholders(p, i).items(), key=lambda kv: -len(kv[0])
        ):
            text = text.replace(key, value)
        d = case_dir(folder, i)
        d.mkdir(exist_ok=True)
        (d / INPUT_FILE).write_text(text, encoding="utf-8")
    print(f"  [adaptateur] {ne} cas préparés dans {folder}")


def gather(folder):
    """Read the results of every case into sorties.npz."""
    with np.load(folder / "parametres.npz") as f:
        ne = len(next(f[k] for k in f if not k.endswith(".abscisse")))
    cases = [read_case(case_dir(folder, i)) for i in range(ne)]
    sorties = {}
    for series in cases[0]:
        t = np.asarray(cases[0][series][0], dtype=float)
        rows = []
        for c in cases:
            ti, yi = (np.asarray(a, dtype=float) for a in c[series])
            # Abscissas differ from case to case (adaptive time step):
            # brought back to those of case 0.
            if ti.shape == t.shape and np.allclose(ti, t):
                rows.append(yi)
            else:
                rows.append(np.interp(t, ti, yi, left=np.nan, right=np.nan))
        sorties[series], sorties[f"{series}.abscisse"] = np.stack(rows), t
    np.savez(folder / "sorties.npz", **sorties)
    print(f"  [adaptateur] {ne} cas rassemblés -> {folder / 'sorties.npz'}")


if __name__ == "__main__":
    action, folder = sys.argv[1], Path(sys.argv[2])
    {"preparer": prepare, "rassembler": gather}[action](folder)
