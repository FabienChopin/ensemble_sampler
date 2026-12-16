"""`esmda run`: exchange files, commands, reproducibility, resume, refusals.

Everything goes through the command, as for a user: main(["run", yaml]).
The simulation code is a one-line Python model written in each test.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import make_case, read_arrays, write_calcul

from esmda.cli import main

ONE_SCALAR = "  a: {loi: normale, bande: {entre: [0.0, 1.0]}}\n"
Y_SCALAR = "  y: {valeur: 0.5, sigma: 0.1}\n"
Y_EQUALS_A = "np.savez(d + '/sorties.npz', y=p['a'])"
MODEL = 'python3 modele.py "$DOSSIER"'


@pytest.fixture(scope="module")
def inversion(tmp_path_factory):
    """Return an inversion run once; the tests only read it.

    A scalar « a », a curve « k » on 3 points, a scalar measurement;
    10 members, 2 iterations.
    """
    path = make_case(
        tmp_path_factory.mktemp("inversion"),
        ONE_SCALAR
        + "  k: {abscisse: t, loi: lognormale, bande: {entre: [1.0, 2.0]}, "
        "noyau: gaussien, longueur_correlation: 1.0}\n",
        Y_SCALAR,
        Y_EQUALS_A,
        abscissas="  t: {debut: 0.0, fin: 2.0, points: 3}\n",
    )
    assert main(["run", str(path)]) == 0
    return path


@pytest.mark.parametrize(
    "k", [0, 1, 2], ids=["prior", "iteration 1", "posterior"]
)
def test_each_iteration_folder_holds_the_documented_files(inversion, k):
    folder = inversion.parent / "resultats" / f"iteration_{k}"

    with np.load(folder / "parametres.npz") as p:
        shapes = {name: p[name].shape for name in p}

    assert shapes == {"a": (10,), "k": (10, 3), "k.abscisse": (3,)}
    assert np.load(folder / "m.npy").shape == (10, 4)  # Nm = 1 + 3
    assert np.load(folder / "d.npy").shape == (10, 1)  # Nd = 1
    assert (folder / "sorties.npz").is_file()


def test_no_folder_beyond_the_posterior(inversion):
    folders = (inversion.parent / "resultats").glob("iteration_*")

    assert sorted(p.name for p in folders) == [
        "iteration_0",
        "iteration_1",
        "iteration_2",
    ]


def test_work_folder_keeps_a_copy_of_the_yaml(inversion):
    copy = inversion.parent / "resultats" / "config.yaml"

    assert copy.read_text() == inversion.read_text()


def test_commands_receive_the_iteration_variables(tmp_path):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    write_calcul(
        path,
        'echo "$ITERATION $MEMBRES $ITERATIONS $DOSSIER" >> journal.txt',
        MODEL,
    )

    assert main(["run", str(path)]) == 0

    ex = path.parent.resolve()
    assert (ex / "journal.txt").read_text().splitlines() == [
        f"0 10 2 {ex}/resultats/iteration_0",
        f"1 10 2 {ex}/resultats/iteration_1",
        f"2 10 2 {ex}/resultats/iteration_2",
    ]


def test_commands_run_in_the_folder_of_their_calcul_file(tmp_path):
    """calcul.yaml elsewhere than next to the YAML (--calcul).

    The commands start from its folder.
    """
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    code = tmp_path / "code"
    code.mkdir()
    (code / "calcul.yaml").write_text(
        f"commandes: ['pwd > lieu.txt', "
        f"'python3 {path.parent}/modele.py \"$DOSSIER\"']\n"
    )

    calcul = str(code / "calcul.yaml")
    assert main(["run", str(path), "--calcul", calcul]) == 0

    assert (code / "lieu.txt").read_text().strip() == str(code.resolve())


def test_python3_in_commands_is_the_python_running_esmda(tmp_path):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    write_calcul(
        path,
        'python3 -c "import sys; print(sys.prefix)" > prefixe.txt',
        MODEL,
    )

    assert main(["run", str(path)]) == 0

    assert (path.parent / "prefixe.txt").read_text().strip() == sys.prefix


def test_commands_run_in_the_listed_order(tmp_path):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    write_calcul(
        path, "echo un >> ordre.txt", "echo deux >> ordre.txt", MODEL
    )

    assert main(["run", str(path)]) == 0

    order = (path.parent / "ordre.txt").read_text()
    assert order == "un\ndeux\nun\ndeux\n"


def test_run_prints_the_misfit_of_each_series(tmp_path, capfd):
    """A code that always answers 0.8 for a measurement of 0.5 ± 0.1.

    Misfit of 3 sigma, printed for each ensemble.
    """
    path = make_case(
        tmp_path,
        ONE_SCALAR,
        Y_SCALAR,
        "np.savez(d + '/sorties.npz', y=0 * p['a'] + 0.8)",
        iterations=1,
    )

    assert main(["run", str(path)]) == 0

    out = capfd.readouterr().out
    # prior, posterior
    assert len(re.findall(r"^\s*y\s+3\.00\b", out, re.M)) == 2


def test_same_seed_gives_identical_files(tmp_path):
    a = make_case(tmp_path / "a", ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, seed=1)
    b = make_case(tmp_path / "b", ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, seed=1)

    assert main(["run", str(a)]) == 0 and main(["run", str(b)]) == 0

    np.testing.assert_equal(
        read_arrays(a.parent / "resultats"),
        read_arrays(b.parent / "resultats"),
    )


def test_another_seed_gives_another_prior(tmp_path):
    a = make_case(
        tmp_path / "a", ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, seed=1, iterations=1
    )
    c = make_case(
        tmp_path / "c", ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, seed=2, iterations=1
    )

    assert main(["run", str(a)]) == 0 and main(["run", str(c)]) == 0

    m_a, m_c = (
        np.load(p.parent / "resultats" / "iteration_0" / "m.npy")
        for p in (a, c)
    )
    assert not np.array_equal(m_a, m_c)


def test_failed_command_stops_the_run_with_its_exit_code(tmp_path, capfd):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    write_calcul(
        path, "echoue() { return $((40 + 2)); }; echoue", "touch apres"
    )

    assert main(["run", str(path)]) == 1

    err = capfd.readouterr().err
    assert "42" in err and "Traceback" not in err
    assert not (path.parent / "apres").exists()


def test_resume_after_fixing_calcul_yaml_gives_identical_results(tmp_path):
    """Failure at iteration 1, calcul.yaml fixed, then resume.

    calcul.yaml is not part of the fingerprint. Same files as an inversion
    without interruption.
    """
    without = make_case(tmp_path / "sans", ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    with_ = make_case(tmp_path / "avec", ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    write_calcul(with_, '[ "$ITERATION" -lt 1 ]', MODEL)
    assert main(["run", str(without)]) == 0
    assert main(["run", str(with_)]) == 1
    write_calcul(with_, MODEL)

    assert main(["run", str(with_)]) == 0

    np.testing.assert_equal(
        read_arrays(with_.parent / "resultats"),
        read_arrays(without.parent / "resultats"),
    )


def test_existing_outputs_are_not_recomputed_on_resume(tmp_path):
    """sorties.npz is written, then a command fails.

    On resume, the commands of that iteration are not run again.
    """
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    write_calcul(
        path, 'echo "$ITERATION" >> appels.txt', MODEL, "[ -e debloque ]"
    )
    assert main(["run", str(path)]) == 1
    (path.parent / "debloque").touch()

    assert main(["run", str(path)]) == 0

    assert (path.parent / "appels.txt").read_text().split() == ["0", "1"]


def test_finished_run_is_not_recomputed(tmp_path):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    write_calcul(path, 'echo "$ITERATION" >> appels.txt', MODEL)
    assert main(["run", str(path)]) == 0

    assert main(["run", str(path)]) == 0

    assert (path.parent / "appels.txt").read_text().split() == ["0", "1"]


WRONG_OUTPUTS = [
    # series missing
    ("np.savez(d + '/sorties.npz', autre=p['a'])", "« y »"),
    # truncated file
    ("open(d + '/sorties.npz', 'wb').write(b'PK coupe')", "sorties"),
]


@pytest.mark.parametrize(
    "model, at_fault", WRONG_OUTPUTS, ids=["series missing", "truncated file"]
)
def test_invalid_outputs_are_set_aside(tmp_path, capfd, model, at_fault):
    """Clear error, and the faulty file renamed sorties.invalide.npz."""
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, model)

    assert main(["run", str(path)]) == 1

    err = capfd.readouterr().err
    assert at_fault in err and "Traceback" not in err
    iteration_0 = path.parent / "resultats" / "iteration_0"
    assert (iteration_0 / "sorties.invalide.npz").is_file()
    assert not (iteration_0 / "sorties.npz").exists()


def test_invalid_outputs_are_recomputed_on_resume(tmp_path):
    path = make_case(
        tmp_path,
        ONE_SCALAR,
        Y_SCALAR,
        "np.savez(d + '/sorties.npz', autre=p['a'])",
    )
    assert main(["run", str(path)]) == 1
    model = path.parent / "modele.py"
    model.write_text(model.read_text().replace("autre=", "y="))

    assert main(["run", str(path)]) == 0


def test_missing_outputs_reported(tmp_path, capfd):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    write_calcul(path, "true")

    assert main(["run", str(path)]) == 1

    assert "sorties.npz" in capfd.readouterr().err


CASE_WITH_FILES = dict(
    parameters="  k: {abscisse: t, loi: normale, "
    "bande: {reference: ref.txt, ecart: 1.0}, noyau: gaussien, "
    "longueur_correlation: 1.0}\n",
    outputs="  y: {mesures: y.txt, sigma: 0.1}\n",
    model="np.savez(d + '/sorties.npz', y=p['k'], "
    "**{'y.abscisse': p['k.abscisse']})",
    abscissas="  t: {debut: 0.0, fin: 2.0, points: 3}\n",
    files={"ref.txt": "0 1\n2 1\n", "y.txt": "1 1.5\n"},
    iterations=1,
)


@pytest.mark.parametrize(
    "file, before, after",
    [
        ("config.yaml", "sigma: 0.1", "sigma: 0.2"),
        ("ref.txt", "2 1", "2 3"),
        ("y.txt", "1 1.5", "1 1.6"),
    ],
    ids=["yaml value", "reference file", "measurement file"],
)
def test_resume_refused_when_the_configuration_changed(
    tmp_path, capfd, file, before, after
):
    path = make_case(tmp_path, **CASE_WITH_FILES)
    assert main(["run", str(path)]) == 0
    f = path.parent / file
    f.write_text(f.read_text().replace(before, after))

    assert main(["run", str(path)]) == 1

    assert str(path.parent / "resultats") in capfd.readouterr().err


def test_comment_added_to_the_yaml_does_not_block_resume(tmp_path):
    path = make_case(tmp_path, **CASE_WITH_FILES)
    assert main(["run", str(path)]) == 0
    path.write_text("# un commentaire\n" + path.read_text())

    assert main(["run", str(path)]) == 0


def test_non_empty_foreign_work_folder_refused(tmp_path, capfd):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    (path.parent / "resultats").mkdir()
    (path.parent / "resultats" / "autre.txt").touch()

    assert main(["run", str(path)]) == 1

    assert str(path.parent / "resultats") in capfd.readouterr().err
    assert (path.parent / "resultats" / "autre.txt").exists()


def test_work_folder_holding_the_yaml_refused(tmp_path, capfd):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A)
    path.write_text(
        path.read_text().replace("dossier: resultats", "dossier: .")
    )

    assert main(["run", str(path)]) == 1

    assert str(Path(path.parent).resolve()) in capfd.readouterr().err


def test_existing_empty_work_folder_accepted(tmp_path):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    (path.parent / "resultats").mkdir()

    assert main(["run", str(path)]) == 0


def test_nested_work_folder_created(tmp_path):
    path = make_case(tmp_path, ONE_SCALAR, Y_SCALAR, Y_EQUALS_A, iterations=1)
    path.write_text(
        path.read_text().replace(
            "dossier: resultats", "dossier: calculs/2026/inversion_1"
        )
    )

    assert main(["run", str(path)]) == 0

    nested = path.parent / "calculs" / "2026" / "inversion_1"
    assert (nested / "iteration_1" / "d.npy").is_file()
