"""`esmda run` : fichiers d'échange, lancement des commandes, reproductibilité, reprise, refus.

Tout passe par la commande, comme pour un utilisateur : main(["run", yaml]).
Le code de calcul est un modèle Python d'une ligne écrit dans chaque test.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import cas, commandes, tableaux

from esmda.cli import main

UN_SCALAIRE = "  a: {loi: normale, bande: {entre: [0.0, 1.0]}}\n"
Y_SCALAIRE = "  y: {valeur: 0.5, sigma: 0.1}\n"
Y_EGAL_A = "np.savez(d + '/sorties.npz', y=p['a'])"
MODELE = 'python3 modele.py "$DOSSIER"'


@pytest.fixture(scope="module")
def inversion(tmp_path_factory):
    """Un scalaire « a », une courbe « k » sur 3 points, une mesure scalaire ; 10 membres, 2 itérations.
    Calculée une fois ; les tests ne font que la lire."""
    path = cas(tmp_path_factory.mktemp("inversion"),
               UN_SCALAIRE + "  k: {abscisse: t, loi: lognormale, bande: {entre: [1.0, 2.0]}, noyau: gaussien,"
                             " longueur_correlation: 1.0}\n",
               Y_SCALAIRE, Y_EGAL_A, abscisses="  t: {debut: 0.0, fin: 2.0, points: 3}\n")
    assert main(["run", str(path)]) == 0
    return path


@pytest.mark.parametrize("k", [0, 1, 2], ids=["prior", "iteration 1", "posterior"])
def test_each_iteration_folder_holds_the_documented_files(inversion, k):
    dossier = inversion.parent / "resultats" / f"iteration_{k}"

    with np.load(dossier / "parametres.npz") as p:
        formes = {nom: p[nom].shape for nom in p}

    assert formes == {"a": (10,), "k": (10, 3), "k.abscisse": (3,)}
    assert np.load(dossier / "m.npy").shape == (10, 4)                    # Nm = 1 + 3
    assert np.load(dossier / "d.npy").shape == (10, 1)                    # Nd = 1
    assert (dossier / "sorties.npz").is_file()


def test_no_folder_beyond_the_posterior(inversion):
    assert sorted(p.name for p in (inversion.parent / "resultats").glob("iteration_*")) == [
        "iteration_0", "iteration_1", "iteration_2"]


def test_work_folder_keeps_a_copy_of_the_yaml(inversion):
    assert (inversion.parent / "resultats" / "config.yaml").read_text() == inversion.read_text()


def test_commands_receive_the_iteration_variables(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    commandes(path, 'echo "$ITERATION $MEMBRES $ITERATIONS $DOSSIER" >> journal.txt', MODELE)

    assert main(["run", str(path)]) == 0

    ex = path.parent.resolve()
    assert (ex / "journal.txt").read_text().splitlines() == [
        f"0 10 2 {ex}/resultats/iteration_0",
        f"1 10 2 {ex}/resultats/iteration_1",
        f"2 10 2 {ex}/resultats/iteration_2",
    ]


def test_commands_run_in_the_folder_of_their_calcul_file(tmp_path):
    """calcul.yaml ailleurs qu'à côté du YAML de l'inversion (--calcul) : les commandes partent de son dossier."""
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    code = tmp_path / "code"
    code.mkdir()
    (code / "calcul.yaml").write_text(f"commandes: ['pwd > lieu.txt', 'python3 {path.parent}/modele.py \"$DOSSIER\"']\n")

    assert main(["run", str(path), "--calcul", str(code / "calcul.yaml")]) == 0

    assert (code / "lieu.txt").read_text().strip() == str(code.resolve())


def test_python3_in_commands_is_the_python_running_esmda(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    commandes(path, 'python3 -c "import sys; print(sys.prefix)" > prefixe.txt', MODELE)

    assert main(["run", str(path)]) == 0

    assert (path.parent / "prefixe.txt").read_text().strip() == sys.prefix


def test_commands_run_in_the_listed_order(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    commandes(path, "echo un >> ordre.txt", "echo deux >> ordre.txt", MODELE)

    assert main(["run", str(path)]) == 0

    assert (path.parent / "ordre.txt").read_text() == "un\ndeux\nun\ndeux\n"


def test_run_prints_the_misfit_of_each_series(tmp_path, capfd):
    """Code qui répond toujours 0,8 pour une mesure de 0,5 ± 0,1 : écart de 3 sigma, affiché à chaque ensemble."""
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, "np.savez(d + '/sorties.npz', y=0 * p['a'] + 0.8)", iterations=1)

    assert main(["run", str(path)]) == 0

    assert len(re.findall(r"^\s*y\s+3\.00\b", capfd.readouterr().out, re.M)) == 2      # prior, posterior


def test_same_seed_gives_identical_files(tmp_path):
    a = cas(tmp_path / "a", UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, graine=1)
    b = cas(tmp_path / "b", UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, graine=1)

    assert main(["run", str(a)]) == 0 and main(["run", str(b)]) == 0

    np.testing.assert_equal(tableaux(a.parent / "resultats"), tableaux(b.parent / "resultats"))


def test_another_seed_gives_another_prior(tmp_path):
    a = cas(tmp_path / "a", UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, graine=1, iterations=1)
    c = cas(tmp_path / "c", UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, graine=2, iterations=1)

    assert main(["run", str(a)]) == 0 and main(["run", str(c)]) == 0

    m_a, m_c = (np.load(p.parent / "resultats" / "iteration_0" / "m.npy") for p in (a, c))
    assert not np.array_equal(m_a, m_c)


def test_failed_command_stops_the_run_with_its_exit_code(tmp_path, capfd):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    commandes(path, "echoue() { return $((40 + 2)); }; echoue", "touch apres")

    assert main(["run", str(path)]) == 1

    err = capfd.readouterr().err
    assert "42" in err and "Traceback" not in err
    assert not (path.parent / "apres").exists()


def test_resume_after_fixing_calcul_yaml_gives_identical_results(tmp_path):
    """Échec à l'itération 1 ; calcul.yaml corrigé (il ne fait pas partie de l'empreinte), puis
    reprise : mêmes fichiers qu'une inversion sans interruption."""
    sans = cas(tmp_path / "sans", UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    avec = cas(tmp_path / "avec", UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    commandes(avec, '[ "$ITERATION" -lt 1 ]', MODELE)
    assert main(["run", str(sans)]) == 0
    assert main(["run", str(avec)]) == 1
    commandes(avec, MODELE)

    assert main(["run", str(avec)]) == 0

    np.testing.assert_equal(tableaux(avec.parent / "resultats"), tableaux(sans.parent / "resultats"))


def test_existing_outputs_are_not_recomputed_on_resume(tmp_path):
    """sorties.npz écrit, puis une commande échoue : à la reprise, les commandes de cette
    itération ne sont pas relancées."""
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    commandes(path, 'echo "$ITERATION" >> appels.txt', MODELE, "[ -e debloque ]")
    assert main(["run", str(path)]) == 1
    (path.parent / "debloque").touch()

    assert main(["run", str(path)]) == 0

    assert (path.parent / "appels.txt").read_text().split() == ["0", "1"]


def test_finished_run_is_not_recomputed(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    commandes(path, 'echo "$ITERATION" >> appels.txt', MODELE)
    assert main(["run", str(path)]) == 0

    assert main(["run", str(path)]) == 0

    assert (path.parent / "appels.txt").read_text().split() == ["0", "1"]


SORTIES_FAUSSES = [
    ("np.savez(d + '/sorties.npz', autre=p['a'])", "« y »"),                  # série absente
    ("open(d + '/sorties.npz', 'wb').write(b'PK coupe')", "sorties"),          # fichier coupé
]


@pytest.mark.parametrize("modele, fait", SORTIES_FAUSSES, ids=["series missing", "truncated file"])
def test_invalid_outputs_are_set_aside(tmp_path, capfd, modele, fait):
    """Erreur claire, et le fichier fautif renommé sorties.invalide.npz pour examen."""
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, modele)

    assert main(["run", str(path)]) == 1

    err = capfd.readouterr().err
    assert fait in err and "Traceback" not in err
    iteration_0 = path.parent / "resultats" / "iteration_0"
    assert (iteration_0 / "sorties.invalide.npz").is_file() and not (iteration_0 / "sorties.npz").exists()


def test_invalid_outputs_are_recomputed_on_resume(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, "np.savez(d + '/sorties.npz', autre=p['a'])")
    assert main(["run", str(path)]) == 1
    (path.parent / "modele.py").write_text((path.parent / "modele.py").read_text().replace("autre=", "y="))

    assert main(["run", str(path)]) == 0


def test_missing_outputs_reported(tmp_path, capfd):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    commandes(path, "true")

    assert main(["run", str(path)]) == 1

    assert "sorties.npz" in capfd.readouterr().err


CAS_FICHIERS = dict(
    parametres="  k: {abscisse: t, loi: normale, bande: {reference: ref.txt, ecart: 1.0}, noyau: gaussien,"
               " longueur_correlation: 1.0}\n",
    sorties="  y: {mesures: y.txt, sigma: 0.1}\n",
    modele="np.savez(d + '/sorties.npz', y=p['k'], **{'y.abscisse': p['k.abscisse']})",
    abscisses="  t: {debut: 0.0, fin: 2.0, points: 3}\n",
    fichiers={"ref.txt": "0 1\n2 1\n", "y.txt": "1 1.5\n"},
    iterations=1,
)


@pytest.mark.parametrize("fichier, avant, apres", [
    ("config.yaml", "sigma: 0.1", "sigma: 0.2"),
    ("ref.txt", "2 1", "2 3"),
    ("y.txt", "1 1.5", "1 1.6"),
], ids=["yaml value", "reference file", "measurement file"])
def test_resume_refused_when_the_configuration_changed(tmp_path, capfd, fichier, avant, apres):
    path = cas(tmp_path, **CAS_FICHIERS)
    assert main(["run", str(path)]) == 0
    f = path.parent / fichier
    f.write_text(f.read_text().replace(avant, apres))

    assert main(["run", str(path)]) == 1

    assert str(path.parent / "resultats") in capfd.readouterr().err


def test_comment_added_to_the_yaml_does_not_block_resume(tmp_path):
    path = cas(tmp_path, **CAS_FICHIERS)
    assert main(["run", str(path)]) == 0
    path.write_text("# un commentaire\n" + path.read_text())

    assert main(["run", str(path)]) == 0


def test_non_empty_foreign_work_folder_refused(tmp_path, capfd):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    (path.parent / "resultats").mkdir()
    (path.parent / "resultats" / "autre.txt").touch()

    assert main(["run", str(path)]) == 1

    assert str(path.parent / "resultats") in capfd.readouterr().err
    assert (path.parent / "resultats" / "autre.txt").exists()


def test_work_folder_holding_the_yaml_refused(tmp_path, capfd):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A)
    path.write_text(path.read_text().replace("dossier: resultats", "dossier: ."))

    assert main(["run", str(path)]) == 1

    assert str(Path(path.parent).resolve()) in capfd.readouterr().err


def test_existing_empty_work_folder_accepted(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    (path.parent / "resultats").mkdir()

    assert main(["run", str(path)]) == 0


def test_nested_work_folder_created(tmp_path):
    path = cas(tmp_path, UN_SCALAIRE, Y_SCALAIRE, Y_EGAL_A, iterations=1)
    path.write_text(path.read_text().replace("dossier: resultats", "dossier: calculs/2026/inversion_1"))

    assert main(["run", str(path)]) == 0

    assert (path.parent / "calculs" / "2026" / "inversion_1" / "iteration_1" / "d.npy").is_file()
