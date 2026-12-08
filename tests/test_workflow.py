import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "exemple"))

from esmda.cli import main  # noqa: E402
from esmda.config import load_config  # noqa: E402
from esmda.core import esmda_update  # noqa: E402
from esmda.prior import Prior  # noqa: E402
from esmda.workflow import RunError, run  # noqa: E402
from simulateur_jouet import read_layout, simulate  # noqa: E402


def make_example(tmp_path, **esmda_overrides):
    """Copie l'exemple avec un petit ensemble, renvoie le chemin du YAML."""
    shutil.copytree(ROOT / "exemple", tmp_path / "ex", ignore=shutil.ignore_patterns("resultats", "*.png"))
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"].update({"membres": 60, "iterations": 3}, **esmda_overrides)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def files_of(cfg):
    root = cfg["esmda"]["dossier"]
    return {p.relative_to(root).as_posix(): np.load(p) for p in sorted(root.rglob("*.npy"))}


def test_full_run_layout_and_state(tmp_path):
    cfg = load_config(make_example(tmp_path))
    run(cfg)
    root = cfg["esmda"]["dossier"]
    for k in range(4):                                       # 0..2 + posterior (3)
        d = root / f"iteration_{k}"
        for f in ("u.npy", "x_current.npy", "TC.npy", "G.npy"):
            assert (d / f).exists(), d / f
        assert np.load(d / "x_current.npy").shape == (60, 626)
        assert np.load(d / "G.npy").shape == (60, cfg["donnees"].size)
    assert not (root / "iteration_4").exists()
    state = json.loads((root / "etat.json").read_text(encoding="utf-8"))
    assert state["iterations_terminees"] == 3 and state["posterior_simule"] is True
    np.testing.assert_array_equal(np.loadtxt(root / "positions.txt"), [0.0, 0.0025, 0.005, 0.010])
    assert (root / "config.yaml").exists()


def test_run_matches_manual_loop(tmp_path):
    """Le pilotage par fichiers donne exactement le même résultat qu'une boucle en mémoire."""
    cfg = load_config(make_example(tmp_path))
    run(cfg)
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["donnees"]
    U = prior.sample_u(s["membres"], np.random.default_rng([s["graine"], 0]))
    pos = [srs.position for srs in obs.series]
    for k, a in enumerate(s["alphas"]):
        layout = read_layout(s["dossier"] / "parametres.txt")
        tc = simulate(Prior.to_physical(U), layout, pos, cfg["grilles"]["temps"], cfg["grilles"]["temperature"])
        G = obs.build_G_from_tc(tc)
        U = esmda_update(U, G, obs.d_obs, obs.r_var, a, np.random.default_rng([s["graine"], k + 1]))
    np.testing.assert_allclose(np.load(s["dossier"] / "iteration_3" / "u.npy"), U, rtol=1e-12)


def test_interrupted_run_resumes_identically(tmp_path):
    ref_cfg = load_config(make_example(tmp_path / "a"))
    run(ref_cfg)

    # la simulation de l'itération 1 échoue une fois, puis fonctionne
    path = make_example(tmp_path / "b")
    flaky = path.parent / "simu_capricieuse.py"
    flaky.write_text(
        "import sys, pathlib, subprocess\n"
        "d = pathlib.Path(sys.argv[1]); flag = d.parent / 'deja_echoue'\n"
        "if d.name == 'iteration_1' and not flag.exists():\n"
        "    flag.touch(); sys.exit(3)\n"
        "subprocess.run([sys.executable, 'simulateur_jouet.py', str(d)], check=True)\n",
        encoding="utf-8",
    )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"]["simulation"] = "{python} simu_capricieuse.py {dossier}"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")

    cfg = load_config(path)
    with pytest.raises(RunError, match="code de retour 3"):
        run(cfg)
    state = json.loads((cfg["esmda"]["dossier"] / "etat.json").read_text(encoding="utf-8"))
    assert state["iterations_terminees"] == 1
    run(load_config(path))                                   # reprise

    a, b = files_of(ref_cfg), files_of(cfg)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_resume_refused_if_config_changed(tmp_path):
    path = make_example(tmp_path, iterations=1)
    run(load_config(path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["donnees"]["thermocouple_1"]["sigma"] = 3.0
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(RunError, match="a changé"):
        run(load_config(path))


def test_resume_refused_if_measurement_file_changed(tmp_path):
    path = make_example(tmp_path, iterations=1)
    run(load_config(path))
    f = path.parent / "mesures" / "thermocouple_2.txt"
    f.write_text(f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RunError, match="a changé"):
        run(load_config(path))


def test_missing_tc_after_command(tmp_path):
    path = make_example(tmp_path, simulation="{python} -c pass {dossier}")
    with pytest.raises(RunError, match="TC.npy est absent"):
        run(load_config(path))


def test_wrong_tc_shape_reported(tmp_path):
    path = make_example(tmp_path)
    bad = path.parent / "simu_axes_inverses.py"
    bad.write_text(
        "import sys, numpy as np, pathlib\nd = pathlib.Path(sys.argv[1])\n"
        "X = np.load(d / 'x_current.npy'); np.save(d / 'TC.npy', np.zeros((X.shape[0], 601, 4)))\n",
        encoding="utf-8",
    )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"]["simulation"] = "{python} simu_axes_inverses.py {dossier}"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(RunError, match="Itération 0 : TC.npy : 601 capteurs"):
        run(load_config(path))


def test_non_empty_foreign_folder_refused(tmp_path):
    path = make_example(tmp_path)
    (path.parent / "resultats").mkdir()
    (path.parent / "resultats" / "autre.txt").write_text("x")
    with pytest.raises(RunError, match="n'est pas vide"):
        run(load_config(path))


def test_existing_tc_is_not_recomputed(tmp_path, capsys):
    path = make_example(tmp_path, iterations=1)
    cfg = load_config(path)
    run(cfg)
    root = cfg["esmda"]["dossier"]
    # on simule une interruption juste après la simulation : état remis à 0, TC.npy conservé
    state = json.loads((root / "etat.json").read_text(encoding="utf-8"))
    state["iterations_terminees"] = 0
    (root / "etat.json").write_text(json.dumps(state), encoding="utf-8")
    run(load_config(path))
    assert "déjà présent" in capsys.readouterr().out


def test_cli_check_and_run(tmp_path, capsys):
    path = make_example(tmp_path, iterations=2)
    assert main(["check", str(path)]) == 0
    assert (path.parent / "esmda_check.png").exists()
    out = capsys.readouterr().out
    assert "Configuration valide" in out and "3 ensembles" in out
    assert main(["run", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Inversion terminée : 2/2" in out and "Simulation du posterior" in out


def test_cli_reports_config_error(tmp_path, capsys):
    path = make_example(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"]["simulation"] = "bash lancer.sh"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert main(["check", str(path)]) == 2
    assert "{dossier}" in capsys.readouterr().err


def test_posterior_simulation_resumes(tmp_path):
    """Interruption pendant la simulation du posterior : la reprise ne refait que celle-ci."""
    path = make_example(tmp_path, iterations=2)
    flaky = path.parent / "simu_post.py"
    flaky.write_text(
        "import sys, pathlib, subprocess\n"
        "d = pathlib.Path(sys.argv[1]); flag = d.parent / 'deja_echoue'\n"
        "if d.name == 'iteration_2' and not flag.exists():\n"
        "    flag.touch(); sys.exit(1)\n"
        "subprocess.run([sys.executable, 'simulateur_jouet.py', str(d)], check=True)\n",
        encoding="utf-8",
    )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"]["simulation"] = "{python} simu_post.py {dossier}"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(RunError, match="itération 2"):
        run(load_config(path))
    root = load_config(path)["esmda"]["dossier"]
    u_before = np.load(root / "iteration_2" / "u.npy")
    run(load_config(path))
    np.testing.assert_array_equal(np.load(root / "iteration_2" / "u.npy"), u_before)
    assert (root / "iteration_2" / "G.npy").exists()


# ---------------- corrections issues de la revue ----------------

def test_relative_yaml_path_from_another_cwd(tmp_path, monkeypatch):
    """`esmda run exemple/config.yaml` lancé depuis le dossier parent."""
    path = make_example(tmp_path, iterations=1)
    monkeypatch.chdir(tmp_path)
    assert main(["run", str(path.relative_to(tmp_path))]) == 0


def test_path_with_spaces(tmp_path):
    path = make_example(tmp_path / "dossier avec espaces", iterations=1)
    run(load_config(path))
    assert (path.parent / "resultats" / "iteration_1" / "TC.npy").exists()


def test_simulation_command_can_be_fixed_before_resume(tmp_path):
    path = make_example(tmp_path, iterations=2, simulation="{python} inexistant.py {dossier}")
    with pytest.raises(RunError, match="a échoué"):
        run(load_config(path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"]["simulation"] = "{python} simulateur_jouet.py {dossier}"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    run(load_config(path))                                    # reprise acceptée


def test_yaml_comments_do_not_block_resume(tmp_path):
    path = make_example(tmp_path, iterations=1)
    run(load_config(path))
    path.write_text("# commentaire ajouté\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    run(load_config(path))


def test_truncated_tc_gives_clear_message(tmp_path):
    path = make_example(tmp_path, iterations=1, simulation="{python} -c pass {dossier}")
    cfg = load_config(path)
    root = cfg["esmda"]["dossier"]
    with pytest.raises(RunError):
        run(cfg)
    (root / "iteration_0" / "TC.npy").write_bytes(b"\x93NUMPY tronque")
    with pytest.raises(RunError, match="TC.invalide.npy"):
        run(load_config(path))
    assert (root / "iteration_0" / "TC.invalide.npy").exists()
    assert not (root / "iteration_0" / "TC.npy").exists()


def test_interrupted_initialisation_is_resumable(tmp_path):
    path = make_example(tmp_path, iterations=1)
    root = path.parent / "resultats"
    (root / "iteration_0").mkdir(parents=True)
    shutil.copy(path, root / "config.yaml")
    (root / "positions.txt").write_text("0\n")
    run(load_config(path))
    assert json.loads((root / "etat.json").read_text(encoding="utf-8"))["posterior_simule"]


def test_folder_that_is_a_file(tmp_path):
    path = make_example(tmp_path)
    (path.parent / "resultats").write_text("x")
    with pytest.raises(RunError, match="fichier existant"):
        run(load_config(path))



def test_invalid_tc_is_resimulated_after_fix(tmp_path):
    """TC.npy de mauvaise forme : mis de côté, puis re-simulé une fois l'extracteur corrigé."""
    path = make_example(tmp_path, iterations=1)
    bad = path.parent / "simu.py"
    bad.write_text(
        "import sys, numpy as np, pathlib, subprocess\nd = pathlib.Path(sys.argv[1])\n"
        "if (d.parent.parent / 'casse').exists():\n"
        "    X = np.load(d / 'x_current.npy'); np.save(d / 'TC.npy', np.zeros((X.shape[0], 601, 4)))\n"
        "else:\n"
        "    subprocess.run([sys.executable, 'simulateur_jouet.py', str(d)], check=True)\n",
        encoding="utf-8",
    )
    (path.parent / "casse").touch()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"]["simulation"] = "{python} simu.py {dossier}"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(RunError, match="601 capteurs"):
        run(load_config(path))
    (path.parent / "casse").unlink()                        # extracteur « corrigé »
    run(load_config(path))
    assert (path.parent / "resultats" / "iteration_1" / "G.npy").exists()


def test_numeric_series_and_parameter_names(tmp_path):
    def edit(raw):
        raw["donnees"] = {i + 1: v for i, v in enumerate(raw["donnees"].values())}
        raw["parametres"] = {(10 if k == "conductivite" else k): v for k, v in raw["parametres"].items()}
    path = make_example(tmp_path, iterations=1)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")); edit(raw)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert main(["check", str(path)]) == 0
    run(load_config(path))


def test_work_folder_containing_the_yaml_is_refused(tmp_path):
    path = make_example(tmp_path, dossier=".")
    with pytest.raises(RunError, match="contient le fichier de configuration"):
        run(load_config(path))




def test_environment_variable_in_work_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ESMDA_TEST_SCRATCH", str(tmp_path / "scratch"))
    path = make_example(tmp_path, iterations=1, dossier="$ESMDA_TEST_SCRATCH/inv")
    cfg = load_config(path)
    assert cfg["esmda"]["dossier"] == (tmp_path / "scratch" / "inv").resolve()
    run(cfg)


# ---------------- 4e revue ----------------


def test_unset_environment_variable_refused(tmp_path, monkeypatch):
    from esmda.config import ConfigError
    monkeypatch.delenv("ESMDA_VARIABLE_ABSENTE", raising=False)
    path = make_example(tmp_path, dossier="$ESMDA_VARIABLE_ABSENTE/inv")
    with pytest.raises(ConfigError, match="n'est pas définie"):
        load_config(path)


def test_date_like_series_name(tmp_path):
    path = make_example(tmp_path, iterations=1)
    text = path.read_text(encoding="utf-8").replace("  thermocouple_1:", "  2024-03-15:", 1)
    path.write_text(text, encoding="utf-8")
    run(load_config(path))


def test_reordered_parameters_refused_on_resume(tmp_path):
    path = make_example(tmp_path, iterations=1)
    run(load_config(path))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    p = raw["parametres"]
    raw["parametres"] = {k: p[k] for k in ["conductivite", "temperature_surface"]}
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    with pytest.raises(RunError, match="a changé"):
        run(load_config(path))


def test_marker_removed_when_tc_set_aside(tmp_path, capsys):
    path = make_example(tmp_path, iterations=1, simulation="{python} -c pass {dossier}")
    root = load_config(path)["esmda"]["dossier"]
    with pytest.raises(RunError):
        run(load_config(path))
    np.save(root / "iteration_0" / "TC.npy", np.zeros((60, 601, 4)))
    with pytest.raises(RunError, match="601 capteurs"):
        run(load_config(path))
    assert not (root / "iteration_0" / "simulation_lancee.txt").exists()


def test_placeholder_text_inside_folder_path_is_not_replaced_twice(tmp_path):
    path = make_example(tmp_path, iterations=1, dossier="runs_{python}")
    run(load_config(path))
    assert (path.parent / "runs_{python}" / "iteration_1" / "TC.npy").exists()


def test_cli_figure_in_missing_folder(tmp_path, capsys):
    path = make_example(tmp_path)
    assert main(["check", str(path), "--figure", str(tmp_path / "absent" / "f.png")]) == 1
    assert "impossible d'écrire la figure" in capsys.readouterr().err


def test_cli_latin1_yaml(tmp_path, capsys):
    path = make_example(tmp_path)
    path.write_bytes(("# réglages\n" + path.read_text(encoding="utf-8")).encode("latin-1", "replace"))
    assert main(["check", str(path)]) == 2
    assert "UTF-8" in capsys.readouterr().err
