"""Adaptateur CDL (adaptateurs/cdl/preparer_membre.py), appelé comme dans calculer_membre.sh :
le cas de base recopié, où seules les variables du prior prennent les valeurs du membre."""
import re
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT

SCRIPT = ROOT / "adaptateurs" / "cdl" / "preparer_membre.py"
BASE = (ROOT / "adaptateurs" / "cdl" / "cas_de_base.cdl").read_text(encoding="utf-8")
X = np.linspace(300.0, 1500.0, 10)


def preparer(tmp_path, parametres, membre=1, base=BASE):
    """Lance le script pour un membre ; renvoie (code de retour, texte du CDL ou message d'erreur)."""
    np.savez(tmp_path / "parametres.npz", **parametres)
    (tmp_path / "base.cdl").write_text(base, encoding="utf-8")
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "parametres.npz"), str(membre),
                        str(tmp_path / "base.cdl"), str(tmp_path / "membre.cdl")], capture_output=True, text=True)
    sortie = (tmp_path / "membre.cdl").read_text(encoding="utf-8") if r.returncode == 0 else r.stderr
    return r.returncode, sortie


def donnees(cdl, nom):
    """Valeurs de « nom » dans la section data: d'un CDL."""
    texte = re.search(rf"^\s*{nom}\s*=(.*?);", cdl.split("\ndata:", 1)[1], re.M | re.S).group(1)
    return np.array(texte.split(","), float)


def test_curve_takes_the_discretisation_of_the_prior(tmp_path):
    """5 points dans le cas de base, 10 dans le prior : dimension, abscisse et valeurs remplacées."""
    k = np.vstack([3 + X / 1000, 4 + X / 1000])

    code, cdl = preparer(tmp_path, {"conductivity": k, "conductivity.abscisse": X})

    assert code == 0
    assert re.search(r"^\s*n_cond = 10 ;", cdl, re.M)
    np.testing.assert_array_equal(donnees(cdl, "temp_cond"), X)
    np.testing.assert_array_equal(donnees(cdl, "conductivity"), k[1])


def test_scalar_fills_every_value_of_an_array_variable(tmp_path):
    code, cdl = preparer(tmp_path, {"density": np.array([7700.0, 7900.0])})

    assert code == 0
    np.testing.assert_array_equal(donnees(cdl, "density"), [7900.0, 7900.0, 7900.0])


def test_values_written_with_all_their_digits(tmp_path):
    code, cdl = preparer(tmp_path, {"epaisseur": np.array([1 / 3, 2 / 3])})

    assert code == 0
    assert donnees(cdl, "epaisseur")[0] == 2 / 3


def test_variables_outside_the_prior_are_copied_unchanged(tmp_path):
    """Seule « density » est calibrée : le reste du fichier, unités comprises, est identique."""
    code, cdl = preparer(tmp_path, {"density": np.array([7700.0, 7900.0])})

    sans_density = re.compile(r"^ density = [^;]*;\n", re.M)
    assert code == 0 and sans_density.sub("", cdl) == sans_density.sub("", BASE)


@pytest.mark.parametrize("parametres, base, fait", [
    ({"conductivit": np.array([1.0, 2.0])}, BASE, "« conductivit »"),
    ({"density": np.ones((2, 2))}, BASE, "density"),
    ({"conductivity": np.ones((2, 10)), "conductivity.abscisse": X},
     BASE.replace("\tdouble density(n_maille) ;", "\tdouble density(n_maille) ;\n\tdouble cp(n_cond) ;"),
     "conductivity"),
    ({"conductivity": np.ones((2, 10)), "conductivity.abscisse": X},
     BASE.replace("n_cond = 5 ;", "n_cond = UNLIMITED ; // (5 currently)"), "n_cond"),
    ({"epaisseur": np.array([1.0, 2.0])}, BASE.replace(" epaisseur = 0.01 ;\n", ""), "epaisseur"),
], ids=["misspelled name", "wrong number of values", "two candidate abscissas", "UNLIMITED dimension",
        "declared without values"])
def test_unusable_case_stops_with_the_variable_at_fault(tmp_path, parametres, base, fait):
    code, message = preparer(tmp_path, parametres, base=base)

    assert code != 0 and fait in message and "Traceback" not in message
