"""CDL adapter (adaptateurs/cdl/preparer_membre.py), called as a script.

The base case is copied, and only the variables of the prior take the
values of the member.
"""

import re
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT

SCRIPT = ROOT / "adaptateurs" / "cdl" / "preparer_membre.py"
BASE = (ROOT / "adaptateurs" / "cdl" / "cas_de_base.cdl").read_text(
    encoding="utf-8"
)
X = np.linspace(300.0, 1500.0, 10)


def prepare(tmp_path, parameters, member=1, base=BASE):
    """Run the script for one member.

    Returns:
        (exit code, text of the CDL or error message).
    """
    np.savez(tmp_path / "parametres.npz", **parameters)
    (tmp_path / "base.cdl").write_text(base, encoding="utf-8")
    r = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(tmp_path / "parametres.npz"),
            str(member),
            str(tmp_path / "base.cdl"),
            str(tmp_path / "membre.cdl"),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        output = (tmp_path / "membre.cdl").read_text(encoding="utf-8")
    else:
        output = r.stderr
    return r.returncode, output


def read_data(cdl, name):
    """Return the values of name in the data: section of a CDL."""
    data = cdl.split("\ndata:", 1)[1]
    text = re.search(rf"^\s*{name}\s*=(.*?);", data, re.M | re.S).group(1)
    return np.array(text.split(","), float)


def test_curve_takes_the_discretisation_of_the_prior(tmp_path):
    """5 points in the base case, 10 in the prior.

    Dimension, abscissa and values are replaced.
    """
    k = np.vstack([3 + X / 1000, 4 + X / 1000])

    code, cdl = prepare(
        tmp_path, {"conductivity": k, "conductivity.abscisse": X}
    )

    assert code == 0
    assert re.search(r"^\s*n_cond = 10 ;", cdl, re.M)
    np.testing.assert_array_equal(read_data(cdl, "temp_cond"), X)
    np.testing.assert_array_equal(read_data(cdl, "conductivity"), k[1])


def test_scalar_fills_every_value_of_an_array_variable(tmp_path):
    code, cdl = prepare(tmp_path, {"density": np.array([7700.0, 7900.0])})

    assert code == 0
    np.testing.assert_array_equal(
        read_data(cdl, "density"), [7900.0, 7900.0, 7900.0]
    )


def test_values_written_with_all_their_digits(tmp_path):
    code, cdl = prepare(tmp_path, {"epaisseur": np.array([1 / 3, 2 / 3])})

    assert code == 0
    assert read_data(cdl, "epaisseur")[0] == 2 / 3


def test_variables_outside_the_prior_are_copied_unchanged(tmp_path):
    """Only « density » is calibrated.

    The rest of the file, units included, is identical.
    """
    code, cdl = prepare(tmp_path, {"density": np.array([7700.0, 7900.0])})

    without_density = re.compile(r"^ density = [^;]*;\n", re.M)
    assert code == 0
    assert without_density.sub("", cdl) == without_density.sub("", BASE)


@pytest.mark.parametrize(
    "parameters, base, at_fault",
    [
        ({"conductivit": np.array([1.0, 2.0])}, BASE, "« conductivit »"),
        ({"density": np.ones((2, 2))}, BASE, "density"),
        (
            {"conductivity": np.ones((2, 10)), "conductivity.abscisse": X},
            BASE.replace(
                "\tdouble density(n_maille) ;",
                "\tdouble density(n_maille) ;\n\tdouble cp(n_cond) ;",
            ),
            "conductivity",
        ),
        (
            {"conductivity": np.ones((2, 10)), "conductivity.abscisse": X},
            BASE.replace(
                "n_cond = 5 ;", "n_cond = UNLIMITED ; // (5 currently)"
            ),
            "n_cond",
        ),
        (
            {"epaisseur": np.array([1.0, 2.0])},
            BASE.replace(" epaisseur = 0.01 ;\n", ""),
            "epaisseur",
        ),
    ],
    ids=[
        "misspelled name",
        "wrong number of values",
        "two candidate abscissas",
        "UNLIMITED dimension",
        "declared without values",
    ],
)
def test_unusable_case_stops_with_the_variable_at_fault(
    tmp_path, parameters, base, at_fault
):
    code, message = prepare(tmp_path, parameters, base=base)

    assert code != 0 and at_fault in message and "Traceback" not in message
