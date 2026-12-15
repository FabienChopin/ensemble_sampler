"""Commandes `esmda check | run | results` : enchaînement complet, options, codes de retour.

Codes de retour promis : 0 réussi, 2 erreur de configuration, 1 erreur pendant l'inversion
ou la lecture des résultats (y compris erreur système), 130 interrompu (Ctrl-C). Jamais de
trace Python.
"""
import os
import signal
import subprocess
import sys
import time

from conftest import cas, commandes

from esmda.cli import main

DEUX_SCALAIRES = ("  a: {loi: normale, bande: {entre: [0.0, 1.0]}}\n"
                  "  b: {loi: lognormale, bande: {entre: [1.0, 2.0]}}\n")
Y_SCALAIRE = "  y: {valeur: 1.5, sigma: 0.1}\n"
Y_SOMME = "np.savez(d + '/sorties.npz', y=p['a'] + p['b'])"


def test_check_run_results_write_the_documented_figures(tmp_path):
    """Parcours d'un utilisateur : check, run, results. Deux scalaires : figure des dépendances."""
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME)
    ex = path.parent

    assert main(["check", str(path)]) == 0
    assert main(["run", str(path)]) == 0
    assert main(["results", str(path)]) == 0

    assert (ex / "esmda_check.png").is_file()
    assert sorted(f.name for f in (ex / "resultats").glob("*.png")) == [
        "resultats_correlations.png", "resultats_parametres.png", "resultats_sorties.png"]


def test_check_figure_path_option(tmp_path):
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME)

    assert main(["check", str(path), "--figure", str(tmp_path / "prior.png")]) == 0

    assert (tmp_path / "prior.png").is_file() and not (path.parent / "esmda_check.png").exists()


def test_run_uses_the_calcul_file_given_by_option(tmp_path):
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME, iterations=1)
    commandes(path, "exit 1")                                            # calcul.yaml par défaut : en échec
    (path.parent / "autre.yaml").write_text("commandes: ['python3 modele.py \"$DOSSIER\"']\n")

    assert main(["run", str(path), "--calcul", str(path.parent / "autre.yaml")]) == 0


def test_check_warns_when_calcul_yaml_is_invalid(tmp_path, capfd):
    """check vérifie l'inversion ; un calcul.yaml faux est signalé sans faire échouer check."""
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME)
    (path.parent / "calcul.yaml").write_text("commandes: []\n")

    assert main(["check", str(path)]) == 0

    assert "calcul.yaml" in capfd.readouterr().out


def test_relative_yaml_path_from_another_folder(tmp_path, monkeypatch):
    """Le dossier de travail est placé par rapport au YAML, pas au dossier courant."""
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME, iterations=1)
    monkeypatch.chdir(tmp_path)

    assert main(["run", "cas/config.yaml"]) == 0

    assert (path.parent / "resultats" / "iteration_1" / "d.npy").is_file()


def test_configuration_error_exits_with_2_through_python_m(tmp_path):
    r = subprocess.run([sys.executable, "-m", "esmda", "check", str(tmp_path / "absent.yaml")],
                       capture_output=True, text=True)

    assert r.returncode == 2
    assert "absent.yaml" in r.stderr and "Traceback" not in r.stderr


def test_system_error_exits_with_1(tmp_path, capfd):
    """Dossier de travail impossible à créer (sous un fichier) : erreur système, code 1."""
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME)
    path.write_text(path.read_text().replace("dossier: resultats", "dossier: modele.py/resultats"))

    assert main(["run", str(path)]) == 1

    err = capfd.readouterr().err
    assert "modele.py" in err and "Traceback" not in err


def test_ctrl_c_during_a_run_exits_with_130(tmp_path):
    path = cas(tmp_path, DEUX_SCALAIRES, Y_SCALAIRE, Y_SOMME)
    commandes(path, "touch commence; sleep 60")
    p = subprocess.Popen([sys.executable, "-m", "esmda", "run", str(path)], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    limite = time.monotonic() + 30
    while not (path.parent / "commence").exists() and time.monotonic() < limite:
        time.sleep(0.05)
    assert p.poll() is None, "esmda s'est arrêté avant de lancer la commande"

    os.killpg(p.pid, signal.SIGINT)                    # comme Ctrl-C : tout le groupe de processus
    _, err = p.communicate(timeout=30)

    assert p.returncode == 130 and "Traceback" not in err
