"""`esmda run` de bout en bout, avec le simulateur jouet de l'exemple comme code de calcul."""
import numpy as np
import pytest
import yaml
from conftest import ROOT, make_example, npy_files, set_commands
from generer_donnees import generate
from simulateur_jouet import read_layout, simulate

from esmda.cli import main
from esmda.config import load_calcul, load_config
from esmda.core import esmda_update
from esmda.workflow import RunError, run


def run_example(path):
    run(load_config(path), load_calcul(path.parent / "calcul.yaml"))
    return load_config(path)["esmda"]["dossier"]


def test_cli_check_run_results(tmp_path, capfd, monkeypatch):
    path = make_example(tmp_path)
    monkeypatch.chdir(tmp_path)                                   # YAML donné en chemin relatif
    rel = str(path.relative_to(tmp_path))
    assert main(["check", rel]) == 0
    assert "Configuration valide" in capfd.readouterr().out and (path.parent / "esmda_check.png").exists()
    assert main(["run", rel]) == 0
    assert "Inversion terminée : 2 itérations" in capfd.readouterr().out
    assert main(["run", rel]) == 0                                # relance : rien à refaire
    assert "simulateur jouet" not in capfd.readouterr().out
    assert main(["results", rel, "--verite", str(path.parent / "mesures/parametres_vrais.npy")]) == 0
    out = capfd.readouterr().out
    assert "vérité dans la bande" in out
    assert (path.parent / "resultats" / "resultats_sorties.png").exists()


def test_files_match_an_in_memory_loop(tmp_path):
    """Le pilotage par fichiers donne exactement le même résultat qu'une boucle en mémoire."""
    path = make_example(tmp_path)
    root = run_example(path)
    cfg = load_config(path)
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["donnees"]
    layout, pos = read_layout(root / "parametres.txt"), [x.position for x in obs.series]
    U = prior.sample_u(s["membres"], np.random.default_rng([s["graine"], 0]))
    for k in range(s["iterations"] + 1):
        assert np.array_equal(np.load(root / f"iteration_{k}" / "u.npy"), U)
        sorties = simulate(np.exp(U), layout, pos, cfg["grilles"]["temps"], cfg["grilles"]["temperature"])
        G = obs.G_from_sorties(sorties, s["membres"])
        if k < s["iterations"]:
            U = esmda_update(U, G, obs.d_obs, obs.r_var, s["iterations"], np.random.default_rng([s["graine"], k + 1]))
    np.testing.assert_allclose(np.load(root / f"iteration_{s['iterations']}" / "G.npy"), G)


def test_failed_command_then_identical_resume(tmp_path):
    ref = npy_files(run_example(make_example(tmp_path / "a")))
    path = make_example(tmp_path / "b")
    set_commands(path, '[ "$ITERATION" = 1 ] && [ ! -f deja ] && touch deja && exit 3; '
                       'python3 simulateur_jouet.py "$DOSSIER"')
    with pytest.raises(RunError, match="code de retour 3"):
        run_example(path)
    assert npy_files(run_example(path)).keys() == ref.keys()
    for name, a in npy_files(path.parent / "resultats").items():
        np.testing.assert_array_equal(a, ref[name], err_msg=name)


def test_two_commands_and_their_variables(tmp_path):
    """Comme sur un supercalculateur : une commande calcule, une autre rassemble les sorties."""
    path = make_example(tmp_path, iterations=1)
    set_commands(path,
                 'python3 simulateur_jouet.py "$DOSSIER" && mv "$DOSSIER/sorties_code.npy" "$DOSSIER/brut.npy"'
                 ' && echo "$ITERATION $MEMBRES $ITERATIONS" >> journal.txt && test -f "$PARAMETRES" -a -f "$POSITIONS"',
                 'python3 -c "import numpy as np, sys; np.save(sys.argv[1] + \'/sorties_code.npy\', np.load(sys.argv[1] + \'/brut.npy\'))" "$DOSSIER"')
    run_example(path)
    assert (path.parent / "journal.txt").read_text().splitlines() == ["0 60 1", "1 60 1"]


def test_invalid_tc_is_set_aside_and_recomputed(tmp_path):
    path = make_example(tmp_path, iterations=1)
    set_commands(path, 'python3 -c "import numpy as np; np.save(\'$DOSSIER/sorties_code.npy\', np.zeros((60, 601, 4)))"')
    with pytest.raises(RunError, match="attendue \\(60, 4, 601\\)"):
        run_example(path)
    assert (path.parent / "resultats" / "iteration_0" / "sorties_code.invalide.npy").exists()
    set_commands(path, 'python3 simulateur_jouet.py "$DOSSIER"')
    run_example(path)


def test_command_without_outputs(tmp_path):
    path = make_example(tmp_path)
    set_commands(path, "true")
    with pytest.raises(RunError, match="sorties_code.npy est absent"):
        run_example(path)


@pytest.mark.parametrize("change", [
    lambda p: p.write_text(p.read_text().replace("sigma: 2.0", "sigma: 3.0", 1)),
    lambda p: (p.parent / "mesures/thermocouple_2.txt").open("a").write("\n"),
])
def test_resume_refused_if_config_changed(tmp_path, change):
    path = make_example(tmp_path, iterations=1)
    run_example(path)
    path.write_text("# commentaire ajouté\n" + path.read_text())  # un commentaire ne gêne pas
    run_example(path)
    change(path)
    with pytest.raises(RunError, match="a changé"):
        run_example(path)


def test_foreign_folder_refused(tmp_path):
    path = make_example(tmp_path)
    (path.parent / "resultats").mkdir()
    (path.parent / "resultats" / "autre.txt").write_text("x")
    with pytest.raises(RunError, match="n'est pas une inversion"):
        run_example(path)


def test_any_number_of_parameters(tmp_path):
    """1 puis 3 paramètres de noms quelconques, sans rien changer au package."""
    k = {"grille": "temperature", "noyau": "gaussien", "longueur_correlation": 400.0,
         "prior": {"type": "reference_ecart", "fichier": "references/conductivite.txt", "ecart": 1.0}}
    for n in (1, 3):
        path = make_example(tmp_path / str(n), lambda r: r.update(parametres={f"theta_{i}": k for i in range(n)}))
        generate(path, seed=1)                                    # mesures et vérité pour CES paramètres
        root = run_example(path)
        assert [p[0] for p in read_layout(root / "parametres.txt")] == [f"theta_{i}" for i in range(n)]
        obs = load_config(path)["donnees"]
        misfit = lambda k: np.mean(list(obs.misfit(np.load(root / f"iteration_{k}" / "G.npy")).values()))  # noqa: E731
        assert misfit(2) < misfit(0)


def test_example_files_are_consistent():
    """La vérité fournie correspond au prior de l'exemple, et le YAML de l'exemple se relit tel quel."""
    cfg = load_config(ROOT / "exemple" / "config.yaml")
    assert np.load(ROOT / "exemple" / "mesures" / "parametres_vrais.npy").size == cfg["prior"].size
    assert yaml.safe_load((ROOT / "exemple" / "calcul.yaml").read_text())["commandes"]
