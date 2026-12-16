"""The example: vectorised simulator, per-member pipeline, synthetic data.

The vectorised simulator is run by calcul.yaml. The typical "one run per
member" pipeline (adapter + fake code thermo1d) must give the same numbers.
Also the making of synthetic measurements.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, copy_example, read_arrays, write_calcul

from esmda.cli import main
from esmda.config import load_prior

ADAPTER = ROOT / "exemple" / "adaptateur"
THERMO1D = ROOT / "exemple" / "code_jouet" / "thermo1d"
PIPELINE = (
    'rm -rf "$DOSSIER/../iteration_$(( $ITERATION - 1 ))/membres"',
    'seq 0 $(( $MEMBRES - 1 )) | xargs -P "$(nproc)" -I{} '
    'bash adaptateur/calculer_membre.sh "$DOSSIER" {}',
    'python3 adaptateur/concatener.py "$DOSSIER" "$MEMBRES"',
)


def test_the_member_pipeline_is_the_one_documented_in_calcul_yaml():
    """PIPELINE is the per-member pipeline commented in exemple/calcul.yaml."""
    text = (ROOT / "exemple" / "calcul.yaml").read_text(encoding="utf-8")
    assert all(f"#      - {line}\n" in text for line in PIPELINE)


def without_surface_temperature(raw):
    """Remove temperature_surface from the YAML dict."""
    del raw["parametres"]["temperature_surface"]


def without_conductivity(raw):
    """Remove conductivite from the YAML dict."""
    del raw["parametres"]["conductivite"]


@pytest.mark.parametrize(
    "edit",
    [None, without_surface_temperature, without_conductivity],
    ids=["example", "default surface temperature", "default conductivity"],
)
def test_member_pipeline_equals_the_vectorized_simulator_bit_for_bit(
    tmp_path, edit
):
    """The non-regression goes through simulateur_jouet.py.

    It only holds if the per-member pipeline gives exactly the same numbers,
    default inputs included.
    """
    pipeline = copy_example(
        tmp_path / "chaine", members=4, iterations=1, edit=edit
    )
    simulator = copy_example(
        tmp_path / "simulateur", members=4, iterations=1, edit=edit
    )
    write_calcul(pipeline, *PIPELINE)

    assert main(["run", str(pipeline)]) == 0
    assert main(["run", str(simulator)]) == 0

    np.testing.assert_equal(
        read_arrays(pipeline.parent / "resultats"),
        read_arrays(simulator.parent / "resultats"),
    )


def test_only_the_last_iteration_keeps_its_member_folders(tmp_path):
    path = copy_example(tmp_path, members=3, iterations=1)
    write_calcul(path, *PIPELINE)

    assert main(["run", str(path)]) == 0

    results = path.parent / "resultats"
    assert not (results / "iteration_0" / "membres").exists()
    members = (results / "iteration_1" / "membres").iterdir()
    assert sorted(p.name for p in members) == [
        "membre_0000",
        "membre_0001",
        "membre_0002",
    ]


@pytest.fixture
def iteration(tmp_path):
    """Return an iteration folder with parametres.npz of 2 members.

    Drawn from the prior of the example.
    """
    prior = load_prior(ROOT / "exemple" / "config.yaml")
    m = prior.sample_m(2, np.random.default_rng(0))
    np.savez(tmp_path / "parametres.npz", **prior.to_physical(m))
    return tmp_path


def compute_member(folder, i):
    """Run calculer_membre.sh as under `esmda run`.

    « python3 » is the Python running the tests.
    """
    path = [str(Path(sys.executable).parent), os.environ["PATH"]]
    env = dict(os.environ, PATH=os.pathsep.join(path))
    return subprocess.run(
        ["bash", str(ADAPTER / "calculer_membre.sh"), str(folder), str(i)],
        capture_output=True,
        text=True,
        env=env,
    )


def test_finished_member_is_not_recomputed(iteration):
    assert compute_member(iteration, 0).returncode == 0
    witness = iteration / "membres" / "membre_0000" / "temoin"
    witness.touch()

    assert compute_member(iteration, 0).returncode == 0

    assert witness.exists()


def test_interrupted_member_is_recomputed_from_scratch(iteration):
    """Log without the end line (run cut): folder emptied, run redone."""
    assert compute_member(iteration, 0).returncode == 0
    member = iteration / "membres" / "membre_0000"
    (member / "temoin").touch()
    log = member / "thermo1d.log"
    log.write_text("".join(log.read_text().splitlines(keepends=True)[:-1]))

    assert compute_member(iteration, 0).returncode == 0

    assert not (member / "temoin").exists()
    assert log.read_text().splitlines()[-1] == "FIN NORMALE DU CALCUL"


VALID_DECK = """EPAISSEUR 0.01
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


def run_thermo1d(folder):
    """Run thermo1d on jeu.dat in folder."""
    return subprocess.run(
        [sys.executable, str(THERMO1D), "jeu.dat"],
        cwd=folder,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "before, after, at_fault",
    [
        ("NB_PAS 2", "NB_PAS 2\nFOO 1", "FOO"),
        ("FIN\n", "", "FIN"),
        ("EPAISSEUR 0.01\n", "", "EPAISSEUR"),
    ],
    ids=["unknown keyword", "no FIN", "missing keyword"],
)
def test_thermo1d_rejects_a_wrong_deck_naming_the_keyword(
    tmp_path, before, after, at_fault
):
    """The fake code fails like a real one: the adapter must see it.

    Exit code 2, faulty keyword in the log.
    """
    (tmp_path / "jeu.dat").write_text(VALID_DECK.replace(before, after))

    r = run_thermo1d(tmp_path)

    assert r.returncode == 2
    assert at_fault in r.stdout and "FIN NORMALE" not in r.stdout


def test_thermo1d_rejects_an_incomplete_table(tmp_path):
    (tmp_path / "jeu.dat").write_text(
        VALID_DECK.replace("  400 3\nFIN", "FIN")
    )

    r = run_thermo1d(tmp_path)

    assert r.returncode == 2 and "FIN NORMALE" not in r.stdout


def test_thermo1d_valid_deck_ends_normally(tmp_path):
    (tmp_path / "jeu.dat").write_text(VALID_DECK)

    r = run_thermo1d(tmp_path)

    assert r.returncode == 0
    assert r.stdout.splitlines()[-1] == "FIN NORMALE DU CALCUL"
    header = (tmp_path / "sondes.csv").read_text().splitlines()[0]
    assert header == "temps;s"


@pytest.fixture
def generated_data(tmp_path):
    """Return the measurements of generer_donnees.py run on the example.

    thermocouple_1 in « sigma: derniere_colonne », --sigma 3.
    """

    def per_measurement(raw):
        raw["sorties"]["thermocouple_1"]["sigma"] = "derniere_colonne"

    path = copy_example(
        tmp_path, members=2, iterations=1, edit=per_measurement
    )
    r = subprocess.run(
        [
            sys.executable,
            str(path.parent / "generer_donnees.py"),
            str(path),
            "--sigma",
            "3.0",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return path.parent / "mesures"


def test_generated_per_measurement_sigma_is_the_base_sigma_times_half_to_two(
    generated_data,
):
    sigma = np.loadtxt(generated_data / "thermocouple_1.txt")[:, 2]

    assert sigma.min() >= 1.5 and sigma.max() <= 6.0


def test_generated_truth_holds_every_parameter(generated_data):
    with np.load(generated_data / "parametres_vrais.npz") as f:
        names = sorted(f.files)

    assert names == ["conductivite", "temperature_surface"]


def test_generated_data_refuses_a_series_the_simulator_does_not_compute(
    tmp_path,
):
    def unknown(raw):
        raw["sorties"]["pyrometre_arriere"] = {
            "mesures": "mesures/pyrometre_arriere.txt",
            "sigma": 1.0,
        }

    path = copy_example(tmp_path, members=2, iterations=1, edit=unknown)

    r = subprocess.run(
        [sys.executable, str(path.parent / "generer_donnees.py"), str(path)],
        capture_output=True,
        text=True,
    )

    assert r.returncode != 0 and "pyrometre_arriere" in r.stderr
