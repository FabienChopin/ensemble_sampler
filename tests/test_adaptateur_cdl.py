"""Adaptateur CDL (adaptateurs/cdl/preparer_membre.py) : substitution dans le cas de base."""
import importlib.util
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT

DOSSIER = ROOT / "adaptateurs" / "cdl"
spec = importlib.util.spec_from_file_location("preparer_cdl", DOSSIER / "preparer_membre.py")
preparer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparer)

BASE = (DOSSIER / "cas_de_base.cdl").read_text(encoding="utf-8")
X = np.linspace(300.0, 1500.0, 10)
P = {"conductivity": np.vstack([3 + X / 1000, 4 + X / 1000]), "conductivity.abscisse": X,
     "density": np.array([7700.0, 7900.0])}


def lire(cdl):
    entete, data = cdl.split("\ndata:", 1)
    return entete, {n: preparer.valeurs(data, n) for n in ("temp_cond", "conductivity", "density", "epaisseur")}


def test_courbe_redimensionnee_et_scalaire_etendu():
    entete, v = lire(preparer.cdl_membre(BASE, P, 1))
    assert "n_cond = 10 ;" in entete and "n_maille = 3 ;" in entete
    np.testing.assert_array_equal(v["temp_cond"], X)                # tous les chiffres
    np.testing.assert_array_equal(v["conductivity"], 4 + X / 1000)
    np.testing.assert_array_equal(v["density"], [7900.0] * 3)
    np.testing.assert_array_equal(v["epaisseur"], [0.01])             # hors prior : inchangé


def test_rien_dans_le_prior_rien_ne_change():
    assert preparer.cdl_membre(BASE, {}, 0) == BASE


def test_seule_la_variable_du_prior_change():
    resultat = preparer.cdl_membre(BASE, {"density": np.array([7700.0])}, 0)
    assert resultat == BASE.replace("density = 7800, 7800, 7800 ;", "density = 7700.0, 7700.0, 7700.0 ;")


@pytest.mark.parametrize("p, message", [
    ({"conductivit": np.ones(2)}, "« conductivit » (config.yaml) n'est pas une variable du cas de base"),
    ({"density": np.ones((2, 2))}, "« density » : 2 valeurs pour 3 dans le cas de base"),
    ({"epaisseur": np.ones((2, 3)), "epaisseur.abscisse": np.arange(3.0)},
     "« epaisseur » : courbe attendue sur une dimension portant une seule autre variable (son abscisse) ; trouvé []"),
])
def test_erreurs(p, message):
    with pytest.raises(SystemExit, match=re.escape(message)):
        preparer.cdl_membre(BASE, p, 0)


def test_abscisse_ambigue():
    base = BASE.replace("\tdouble density(n_maille) ;", "\tdouble density(n_maille) ;\n\tdouble cp(n_cond) ;")
    with pytest.raises(SystemExit, match=r"trouvé \['temp_cond', 'cp'\]"):
        preparer.cdl_membre(base, P, 0)


def test_ligne_de_commande(tmp_path):
    np.savez(tmp_path / "parametres.npz", **P)
    subprocess.run([sys.executable, DOSSIER / "preparer_membre.py", tmp_path / "parametres.npz", "0",
                    DOSSIER / "cas_de_base.cdl", tmp_path / "membre.cdl"], check=True)
    assert (tmp_path / "membre.cdl").read_text(encoding="utf-8") == preparer.cdl_membre(BASE, P, 0)


@pytest.mark.skipif(shutil.which("ncgen") is None, reason="ncgen absent (paquet netcdf-bin)")
def test_ncgen_netcdf3(tmp_path):
    from scipy.io import netcdf_file
    (tmp_path / "membre.cdl").write_text(preparer.cdl_membre(BASE, P, 1), encoding="utf-8")
    subprocess.run(["ncgen", "-k", "nc3", "-o", tmp_path / "membre.nc", tmp_path / "membre.cdl"], check=True)
    with netcdf_file(tmp_path / "membre.nc", mmap=False) as f:
        np.testing.assert_array_equal(f.variables["conductivity"][:], 4 + X / 1000)
        np.testing.assert_array_equal(f.variables["temp_cond"][:], X)
