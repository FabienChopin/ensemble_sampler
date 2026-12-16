"""L'exemple : le simulateur vectorisé (calcul.yaml), la chaîne type « un calcul par membre »
(adaptateur + faux code thermo1d) qui doit donner les mêmes nombres, et la fabrication des mesures
synthétiques."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, commandes, copie_exemple, tableaux

from esmda.cli import main
from esmda.config import load_prior

ADAPTATEUR = ROOT / "exemple" / "adaptateur"
THERMO1D = ROOT / "exemple" / "code_jouet" / "thermo1d"
CHAINE = ('rm -rf "$DOSSIER/../iteration_$(( $ITERATION - 1 ))/membres"',
          'seq 0 $(( $MEMBRES - 1 )) | xargs -P "$(nproc)" -I{} bash adaptateur/calculer_membre.sh "$DOSSIER" {}',
          'python3 adaptateur/concatener.py "$DOSSIER" "$MEMBRES"')


def test_the_member_chain_is_the_one_documented_in_calcul_yaml():
    """CHAINE est la chaîne type donnée en commentaire dans exemple/calcul.yaml."""
    texte = (ROOT / "exemple" / "calcul.yaml").read_text(encoding="utf-8")
    assert all(f"#      - {ligne}\n" in texte for ligne in CHAINE)


def sans_temperature_surface(raw):
    del raw["parametres"]["temperature_surface"]


def sans_conductivite(raw):
    del raw["parametres"]["conductivite"]


@pytest.mark.parametrize("edit", [None, sans_temperature_surface, sans_conductivite],
                         ids=["example", "default surface temperature", "default conductivity"])
def test_member_chain_equals_the_vectorized_simulator_bit_for_bit(tmp_path, edit):
    """La non-régression passe par simulateur_jouet.py ; elle ne vaut que si la chaîne un calcul
    par membre donne exactement les mêmes nombres, entrées par défaut comprises."""
    chaine = copie_exemple(tmp_path / "chaine", membres=4, iterations=1, edit=edit)
    simulateur = copie_exemple(tmp_path / "simulateur", membres=4, iterations=1, edit=edit)
    commandes(chaine, *CHAINE)

    assert main(["run", str(chaine)]) == 0
    assert main(["run", str(simulateur)]) == 0

    np.testing.assert_equal(tableaux(chaine.parent / "resultats"), tableaux(simulateur.parent / "resultats"))


def test_only_the_last_iteration_keeps_its_member_folders(tmp_path):
    path = copie_exemple(tmp_path, membres=3, iterations=1)
    commandes(path, *CHAINE)

    assert main(["run", str(path)]) == 0

    resultats = path.parent / "resultats"
    assert not (resultats / "iteration_0" / "membres").exists()
    assert sorted(p.name for p in (resultats / "iteration_1" / "membres").iterdir()) == [
        "membre_0000", "membre_0001", "membre_0002"]


@pytest.fixture
def iteration(tmp_path):
    """Un dossier d'itération avec le parametres.npz de 2 membres tirés dans le prior de l'exemple."""
    prior = load_prior(ROOT / "exemple" / "config.yaml")
    np.savez(tmp_path / "parametres.npz", **prior.to_physical(prior.sample_m(2, np.random.default_rng(0))))
    return tmp_path


def calculer_membre(dossier, i):
    """Comme sous `esmda run` : « python3 » est le Python qui lance les tests."""
    env = dict(os.environ, PATH=os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]]))
    return subprocess.run(["bash", str(ADAPTATEUR / "calculer_membre.sh"), str(dossier), str(i)],
                          capture_output=True, text=True, env=env)


def test_finished_member_is_not_recomputed(iteration):
    assert calculer_membre(iteration, 0).returncode == 0
    temoin = iteration / "membres" / "membre_0000" / "temoin"
    temoin.touch()

    assert calculer_membre(iteration, 0).returncode == 0

    assert temoin.exists()


def test_interrupted_member_is_recomputed_from_scratch(iteration):
    """Journal sans la ligne de fin (calcul coupé) : dossier vidé, calcul refait jusqu'au bout."""
    assert calculer_membre(iteration, 0).returncode == 0
    membre = iteration / "membres" / "membre_0000"
    (membre / "temoin").touch()
    journal = membre / "thermo1d.log"
    journal.write_text("".join(journal.read_text().splitlines(keepends=True)[:-1]))

    assert calculer_membre(iteration, 0).returncode == 0

    assert not (membre / "temoin").exists()
    assert journal.read_text().splitlines()[-1] == "FIN NORMALE DU CALCUL"


JEU_VALIDE = """EPAISSEUR 0.01
CAPACITE 2e6
TEMPS_FINAL 1.0
NB_PAS 2
SONDES 1
  s 0.0
TEMPERATURE_SURFACE 2
  0 300
  1 400
CONDUCTIVITE 2
  300 3
  400 3
FIN
"""


@pytest.mark.parametrize("avant, apres, fait", [
    ("NB_PAS 2", "NB_PAS 2\nFOO 1", "FOO"),
    ("FIN\n", "", "FIN"),
    ("EPAISSEUR 0.01\n", "", "EPAISSEUR"),
], ids=["unknown keyword", "no FIN", "missing keyword"])
def test_thermo1d_rejects_a_wrong_deck_naming_the_keyword(tmp_path, avant, apres, fait):
    """Le faux code échoue comme un vrai (code 2, mot-clé fautif dans le journal) : l'adaptateur doit le voir."""
    (tmp_path / "jeu.dat").write_text(JEU_VALIDE.replace(avant, apres))

    r = subprocess.run([sys.executable, str(THERMO1D), "jeu.dat"], cwd=tmp_path, capture_output=True, text=True)

    assert r.returncode == 2 and fait in r.stdout and "FIN NORMALE" not in r.stdout


def test_thermo1d_rejects_an_incomplete_table(tmp_path):
    (tmp_path / "jeu.dat").write_text(JEU_VALIDE.replace("  400 3\nFIN", "FIN"))

    r = subprocess.run([sys.executable, str(THERMO1D), "jeu.dat"], cwd=tmp_path, capture_output=True, text=True)

    assert r.returncode == 2 and "FIN NORMALE" not in r.stdout


def test_thermo1d_valid_deck_ends_normally(tmp_path):
    (tmp_path / "jeu.dat").write_text(JEU_VALIDE)

    r = subprocess.run([sys.executable, str(THERMO1D), "jeu.dat"], cwd=tmp_path, capture_output=True, text=True)

    assert r.returncode == 0 and r.stdout.splitlines()[-1] == "FIN NORMALE DU CALCUL"
    assert (tmp_path / "sondes.csv").read_text().splitlines()[0] == "temps;s"


@pytest.fixture
def donnees_generees(tmp_path):
    """generer_donnees.py lancé sur l'exemple, thermocouple_1 en « sigma: derniere_colonne », --sigma 3."""
    def par_mesure(raw):
        raw["sorties"]["thermocouple_1"]["sigma"] = "derniere_colonne"
    path = copie_exemple(tmp_path, membres=2, iterations=1, edit=par_mesure)
    r = subprocess.run([sys.executable, str(path.parent / "generer_donnees.py"), str(path), "--sigma", "3.0"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path.parent / "mesures"


def test_generated_per_measurement_sigma_is_the_base_sigma_times_half_to_two(donnees_generees):
    sigma = np.loadtxt(donnees_generees / "thermocouple_1.txt")[:, 2]

    assert sigma.min() >= 1.5 and sigma.max() <= 6.0


def test_generated_truth_holds_every_parameter(donnees_generees):
    with np.load(donnees_generees / "parametres_vrais.npz") as f:
        noms = sorted(f.files)

    assert noms == ["conductivite", "temperature_surface"]


def test_generated_data_refuses_a_series_the_simulator_does_not_compute(tmp_path):
    def inconnue(raw):
        raw["sorties"]["pyrometre_arriere"] = {"mesures": "mesures/pyrometre_arriere.txt", "sigma": 1.0}
    path = copie_exemple(tmp_path, membres=2, iterations=1, edit=inconnue)

    r = subprocess.run([sys.executable, str(path.parent / "generer_donnees.py"), str(path)],
                       capture_output=True, text=True)

    assert r.returncode != 0 and "pyrometre_arriere" in r.stderr
