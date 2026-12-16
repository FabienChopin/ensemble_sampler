"""Commands `esmda check | run | results`: full sequence, options, exit codes.

Promised exit codes: 0 success, 2 configuration error, 1 error during the
inversion or while reading the results (system errors included), 130
interrupted (Ctrl-C). Never a Python traceback.
"""

import os
import signal
import subprocess
import sys
import time

from conftest import make_case, write_calcul

from esmda.cli import main

TWO_SCALARS = (
    "  a: {loi: normale, bande: {entre: [0.0, 1.0]}}\n"
    "  b: {loi: lognormale, bande: {entre: [1.0, 2.0]}}\n"
)
Y_SCALAR = "  y: {valeur: 1.5, sigma: 0.1}\n"
Y_SUM = "np.savez(d + '/sorties.npz', y=p['a'] + p['b'])"


def test_check_run_results_write_the_documented_figures(tmp_path):
    """A user's path: check, run, results.

    Two scalars, so the dependence figure is drawn too.
    """
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM)
    ex = path.parent

    assert main(["check", str(path)]) == 0
    assert main(["run", str(path)]) == 0
    assert main(["results", str(path)]) == 0

    assert (ex / "esmda_check.png").is_file()
    assert sorted(f.name for f in (ex / "resultats").glob("*.png")) == [
        "resultats_correlations.png",
        "resultats_parametres.png",
        "resultats_sorties.png",
    ]


def test_check_figure_path_option(tmp_path):
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM)

    figure = tmp_path / "prior.png"
    assert main(["check", str(path), "--figure", str(figure)]) == 0

    assert figure.is_file()
    assert not (path.parent / "esmda_check.png").exists()


def test_run_uses_the_calcul_file_given_by_option(tmp_path):
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM, iterations=1)
    write_calcul(path, "exit 1")  # default calcul.yaml: failing
    other = path.parent / "autre.yaml"
    other.write_text("commandes: ['python3 modele.py \"$DOSSIER\"']\n")

    assert main(["run", str(path), "--calcul", str(other)]) == 0


def test_check_warns_when_calcul_yaml_is_invalid(tmp_path, capfd):
    """`esmda check` checks the inversion.

    A wrong calcul.yaml is reported without making check fail.
    """
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM)
    (path.parent / "calcul.yaml").write_text("commandes: []\n")

    assert main(["check", str(path)]) == 0

    assert "calcul.yaml" in capfd.readouterr().out


def test_relative_yaml_path_from_another_folder(tmp_path, monkeypatch):
    """The working folder is placed relative to the YAML, not the cwd."""
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM, iterations=1)
    monkeypatch.chdir(tmp_path)

    assert main(["run", "cas/config.yaml"]) == 0

    assert (path.parent / "resultats" / "iteration_1" / "d.npy").is_file()


def test_configuration_error_exits_with_2_through_python_m(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "esmda", "check", str(tmp_path / "x.yaml")],
        capture_output=True,
        text=True,
    )

    assert r.returncode == 2
    assert "x.yaml" in r.stderr and "Traceback" not in r.stderr


def test_system_error_exits_with_1(tmp_path, capfd):
    """Working folder impossible to create (under a file): system error."""
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM)
    path.write_text(
        path.read_text().replace(
            "dossier: resultats", "dossier: modele.py/resultats"
        )
    )

    assert main(["run", str(path)]) == 1

    err = capfd.readouterr().err
    assert "modele.py" in err and "Traceback" not in err


def test_ctrl_c_during_a_run_exits_with_130(tmp_path):
    path = make_case(tmp_path, TWO_SCALARS, Y_SCALAR, Y_SUM)
    write_calcul(path, "touch commence; sleep 60")
    p = subprocess.Popen(
        [sys.executable, "-m", "esmda", "run", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + 30
    while (
        not (path.parent / "commence").exists()
        and time.monotonic() < deadline
    ):
        time.sleep(0.05)
    assert p.poll() is None, "esmda stopped before running the command"

    os.killpg(p.pid, signal.SIGINT)  # like Ctrl-C: the whole process group
    _, err = p.communicate(timeout=30)

    assert p.returncode == 130 and "Traceback" not in err
