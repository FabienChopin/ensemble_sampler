import json
import os
import shutil
import subprocess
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
from esmda.config import load_calcul  # noqa: E402
from esmda.workflow import RunError, init, run, update  # noqa: E402
from simulateur_jouet import read_layout, simulate  # noqa: E402


def make_example(tmp_path, **esmda_overrides):
    """Copie l'exemple avec un petit ensemble, renvoie le chemin du YAML."""
    shutil.copytree(ROOT / "exemple", tmp_path / "ex", ignore=shutil.ignore_patterns("resultats", "*.png"))
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"].update({"membres": 60, "iterations": 3}, **esmda_overrides)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def edit_yaml(path, change):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")


def compute(cfg, k):
    """Le « code de calcul » de l'utilisateur : x_current.npy -> TC.npy (simulateur jouet)."""
    root = cfg["esmda"]["dossier"]
    d = root / f"iteration_{k}"
    pos = np.loadtxt(root / "positions.txt", ndmin=1)
    tc = simulate(np.load(d / "x_current.npy"), read_layout(root / "parametres.txt"), pos,
                  cfg["grilles"]["temps"], cfg["grilles"]["temperature"])
    np.save(d / "TC.npy", tc)


def run_all(cfg, until=None):
    """Ce que fait es_mda.sh : init, puis calcul + update pour i = 0 … Na."""
    init(cfg)
    for k in range(cfg["esmda"]["iterations"] + 1 if until is None else until):
        if not (cfg["esmda"]["dossier"] / f"iteration_{k}" / "TC.npy").exists():
            compute(cfg, k)
        update(cfg, k)


def files_of(cfg):
    root = cfg["esmda"]["dossier"]
    return {p.relative_to(root).as_posix(): np.load(p) for p in sorted(root.rglob("*.npy"))}


def state_of(cfg):
    return json.loads((cfg["esmda"]["dossier"] / "etat.json").read_text(encoding="utf-8"))


# ---------------- enchaînement normal ----------------

def test_full_run_layout_and_state(tmp_path):
    cfg = load_config(make_example(tmp_path))
    run_all(cfg)
    root = cfg["esmda"]["dossier"]
    for k in range(4):                                       # 0..2 + posterior (3)
        d = root / f"iteration_{k}"
        for f in ("u.npy", "x_current.npy", "TC.npy", "G.npy"):
            assert (d / f).exists(), d / f
        assert np.load(d / "x_current.npy").shape == (60, 626)
        assert np.load(d / "G.npy").shape == (60, cfg["donnees"].size)
    assert not (root / "iteration_4").exists()
    state = state_of(cfg)
    assert state["iterations_terminees"] == 3 and state["posterior_simule"] is True
    np.testing.assert_array_equal(np.loadtxt(root / "positions.txt"), [0.0, 0.0025, 0.005, 0.010])
    assert (root / "config.yaml").exists()


def test_steps_match_manual_loop(tmp_path):
    """Le pilotage par fichiers donne exactement le même résultat qu'une boucle en mémoire."""
    cfg = load_config(make_example(tmp_path))
    run_all(cfg)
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
    ref = load_config(make_example(tmp_path / "a"))
    run_all(ref)
    cfg = load_config(make_example(tmp_path / "b"))
    run_all(cfg, until=2)                                    # arrêt après l'update de l'itération 1
    assert state_of(cfg)["iterations_terminees"] == 2
    run_all(load_config(cfg["chemin"]))                      # on relance tout le script
    a, b = files_of(ref), files_of(cfg)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_update_without_iteration_number_takes_the_next(tmp_path):
    cfg = load_config(make_example(tmp_path, iterations=1))
    init(cfg)
    compute(cfg, 0)
    assert update(cfg) == cfg["esmda"]["dossier"] / "iteration_1"
    compute(cfg, 1)
    assert update(cfg) is None
    assert state_of(cfg)["posterior_simule"]


def test_already_done_steps_are_skipped(tmp_path, capsys):
    cfg = load_config(make_example(tmp_path, iterations=1))
    run_all(cfg)
    before = files_of(cfg)
    capsys.readouterr()
    init(cfg)
    update(cfg, 0)
    update(cfg, 1)
    out = capsys.readouterr().out
    assert "déjà initialisée" in out and "Itération 0 déjà assimilée" in out and "Itération 1 déjà" in out
    after = files_of(cfg)
    for k in before:
        np.testing.assert_array_equal(before[k], after[k])


# ---------------- erreurs ----------------

def test_update_before_init(tmp_path):
    with pytest.raises(RunError, match="Lancez d'abord `esmda run`"):
        update(load_config(make_example(tmp_path)), 0)


def test_update_out_of_order_or_range(tmp_path):
    cfg = load_config(make_example(tmp_path))
    init(cfg)
    with pytest.raises(RunError, match="l'itération 0 n'a pas encore été assimilée"):
        update(cfg, 1)
    with pytest.raises(RunError, match="de 0 à 3"):
        update(cfg, 4)


def test_missing_tc(tmp_path):
    cfg = load_config(make_example(tmp_path))
    init(cfg)
    with pytest.raises(RunError, match="TC.npy est absent"):
        update(cfg, 0)


def test_wrong_tc_shape_set_aside_then_redone(tmp_path):
    cfg = load_config(make_example(tmp_path, iterations=1))
    init(cfg)
    d0 = cfg["esmda"]["dossier"] / "iteration_0"
    np.save(d0 / "TC.npy", np.zeros((60, 601, 4)))           # axes inversés
    with pytest.raises(RunError, match="601 capteurs"):
        update(cfg, 0)
    assert (d0 / "TC.invalide.npy").exists() and not (d0 / "TC.npy").exists()
    run_all(cfg)                                              # calcul refait, l'inversion continue
    assert state_of(cfg)["posterior_simule"]


def test_truncated_tc_gives_clear_message(tmp_path):
    cfg = load_config(make_example(tmp_path, iterations=1))
    init(cfg)
    d0 = cfg["esmda"]["dossier"] / "iteration_0"
    (d0 / "TC.npy").write_bytes(b"\x93NUMPY tronque")
    with pytest.raises(RunError, match="TC.invalide.npy"):
        update(cfg, 0)


def test_resume_refused_if_config_changed(tmp_path):
    path = make_example(tmp_path, iterations=1)
    init(load_config(path))
    edit_yaml(path, lambda r: r["donnees"]["thermocouple_1"].update(sigma=3.0))
    cfg = load_config(path)
    with pytest.raises(RunError, match="a changé"):
        init(cfg)
    with pytest.raises(RunError, match="a changé"):
        update(cfg, 0)


def test_resume_refused_if_measurement_file_changed(tmp_path):
    path = make_example(tmp_path, iterations=1)
    init(load_config(path))
    f = path.parent / "mesures" / "thermocouple_2.txt"
    f.write_text(f.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RunError, match="a changé"):
        init(load_config(path))


def test_reordered_parameters_refused_on_resume(tmp_path):
    path = make_example(tmp_path, iterations=1)
    init(load_config(path))
    edit_yaml(path, lambda r: r.update(parametres={k: r["parametres"][k] for k in ["conductivite", "temperature_surface"]}))
    with pytest.raises(RunError, match="a changé"):
        init(load_config(path))


def test_yaml_comments_do_not_block_resume(tmp_path):
    path = make_example(tmp_path, iterations=1)
    init(load_config(path))
    path.write_text("# commentaire ajouté\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    run_all(load_config(path))


def test_non_empty_foreign_folder_refused(tmp_path):
    path = make_example(tmp_path)
    (path.parent / "resultats").mkdir()
    (path.parent / "resultats" / "autre.txt").write_text("x")
    with pytest.raises(RunError, match="n'est pas vide"):
        init(load_config(path))


def test_folder_that_is_a_file(tmp_path):
    path = make_example(tmp_path)
    (path.parent / "resultats").write_text("x")
    with pytest.raises(RunError, match="fichier existant"):
        init(load_config(path))


def test_work_folder_containing_the_yaml_is_refused(tmp_path):
    with pytest.raises(RunError, match="contient le fichier de configuration"):
        init(load_config(make_example(tmp_path, dossier=".")))


def test_interrupted_initialisation_is_resumable(tmp_path):
    path = make_example(tmp_path, iterations=1)
    root = path.parent / "resultats"
    (root / "iteration_0").mkdir(parents=True)
    shutil.copy(path, root / "config.yaml")
    (root / "positions.txt").write_text("0\n")
    run_all(load_config(path))
    assert state_of(load_config(path))["posterior_simule"]


# ---------------- chemins et noms ----------------

def test_path_with_spaces(tmp_path):
    cfg = load_config(make_example(tmp_path / "dossier avec espaces", iterations=1))
    run_all(cfg)
    assert (cfg["esmda"]["dossier"] / "iteration_1" / "G.npy").exists()


def test_environment_variable_in_work_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("ESMDA_TEST_SCRATCH", str(tmp_path / "scratch"))
    cfg = load_config(make_example(tmp_path, iterations=1, dossier="$ESMDA_TEST_SCRATCH/inv"))
    assert cfg["esmda"]["dossier"] == (tmp_path / "scratch" / "inv").resolve()
    run_all(cfg)


def test_unset_environment_variable_refused(tmp_path, monkeypatch):
    from esmda.config import ConfigError
    monkeypatch.delenv("ESMDA_VARIABLE_ABSENTE", raising=False)
    with pytest.raises(ConfigError, match="n'est pas définie"):
        load_config(make_example(tmp_path, dossier="$ESMDA_VARIABLE_ABSENTE/inv"))


def test_date_like_series_name(tmp_path):
    path = make_example(tmp_path, iterations=1)
    path.write_text(path.read_text(encoding="utf-8").replace("  thermocouple_1:", "  2024-03-15:", 1), encoding="utf-8")
    run_all(load_config(path))


def test_numeric_series_and_parameter_names(tmp_path):
    def edit(raw):
        raw["donnees"] = {i + 1: v for i, v in enumerate(raw["donnees"].values())}
        raw["parametres"] = {(10 if k == "conductivite" else k): v for k, v in raw["parametres"].items()}
    path = make_example(tmp_path, iterations=1)
    edit_yaml(path, edit)
    assert main(["check", str(path)]) == 0
    run_all(load_config(path))


# ---------------- ligne de commande ----------------

def set_commands(path, *commands):
    (path.parent / "calcul.yaml").write_text(yaml.safe_dump({"commandes": list(commands)}), encoding="utf-8")
    return load_calcul(path.parent / "calcul.yaml")


def test_cli_check_run_results(tmp_path, capfd, monkeypatch):
    path = make_example(tmp_path, iterations=2)
    monkeypatch.chdir(tmp_path)                              # chemin relatif, lancé d'ailleurs
    rel = str(path.relative_to(tmp_path))
    assert main(["check", rel]) == 0
    out = capfd.readouterr().out
    assert "Configuration valide" in out and "3 ensembles" in out and "1 commande(s)" in out
    assert main(["run", rel]) == 0
    out = capfd.readouterr().out
    assert "Inversion terminée : 2/2" in out and "simulateur jouet" in out
    assert main(["run", rel]) == 0                            # relance : rien à refaire
    assert "simulateur jouet" not in capfd.readouterr().out
    assert main(["results", rel]) == 0


def test_run_matches_step_by_step(tmp_path):
    ref = load_config(make_example(tmp_path / "a"))
    run_all(ref)
    path = make_example(tmp_path / "b")
    run(load_config(path), load_calcul(path.parent / "calcul.yaml"))
    a, b = files_of(ref), files_of(load_config(path))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_two_commands_and_environment_variables(tmp_path):
    """Comme sur le supercalculateur : une commande calcule, une autre rassemble les sorties."""
    path = make_example(tmp_path, iterations=1)
    calcul = set_commands(
        path,
        'mkdir -p "$DOSSIER/cas" && python3 simulateur_jouet.py "$DOSSIER" && mv "$DOSSIER/TC.npy" "$DOSSIER/cas/brut.npy"'
        ' && echo "$ITERATION $MEMBRES $ITERATIONS" >> journal.txt && test -f "$PARAMETRES" && test -f "$POSITIONS"',
        'python3 -c "import numpy as np, sys; d = sys.argv[1]; np.save(d + \'/TC.npy\', np.load(d + \'/cas/brut.npy\'))" "$DOSSIER"',
    )
    run(load_config(path), calcul)
    assert (path.parent / "journal.txt").read_text().splitlines() == ["0 60 1", "1 60 1"]


def test_failed_command_then_resume_identically(tmp_path):
    ref = load_config(make_example(tmp_path / "a"))
    run_all(ref)
    path = make_example(tmp_path / "b")
    calcul = set_commands(path,
                          '[ "$ITERATION" = 1 ] && [ ! -f deja_echoue ] && touch deja_echoue && exit 3; '
                          'python3 simulateur_jouet.py "$DOSSIER"')
    with pytest.raises(RunError, match="code de retour 3"):
        run(load_config(path), calcul)
    assert state_of(load_config(path))["iterations_terminees"] == 1
    run(load_config(path), calcul)                            # reprise
    a, b = files_of(ref), files_of(load_config(path))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_command_that_writes_no_tc(tmp_path):
    path = make_example(tmp_path)
    with pytest.raises(RunError, match="TC.npy est absent"):
        run(load_config(path), set_commands(path, "true"))


def test_existing_tc_is_not_recomputed(tmp_path, capsys):
    path = make_example(tmp_path, iterations=1)
    cfg = load_config(path)
    init(cfg)
    compute(cfg, 0)                                           # calculé à la main avant
    calcul = set_commands(path, '[ "$ITERATION" = 0 ] && exit 1; python3 simulateur_jouet.py "$DOSSIER"')
    run(cfg, calcul)
    assert "déjà présent" in capsys.readouterr().out


def test_missing_or_bad_calcul_file(tmp_path, capsys):
    path = make_example(tmp_path)
    (path.parent / "calcul.yaml").unlink()
    assert main(["run", str(path)]) == 2
    assert "calcul.yaml" in capsys.readouterr().err
    assert main(["check", str(path)]) == 0                    # check prévient sans échouer
    assert "ne pourra pas lancer le code" in capsys.readouterr().out
    (path.parent / "calcul.yaml").write_text("commandes: []\n")
    assert main(["run", str(path)]) == 2
    other = path.parent / "autre.yaml"
    other.write_text('commandes: python3 simulateur_jouet.py "$DOSSIER"\n')
    assert main(["run", str(path), "--calcul", str(other)]) == 0


def test_cli_reports_config_error(tmp_path, capsys):
    path = make_example(tmp_path)
    edit_yaml(path, lambda r: r["esmda"].update(simulation="bash lancer.sh {dossier}"))
    assert main(["run", str(path)]) == 2
    assert "n'existe plus" in capsys.readouterr().err


def test_cli_figure_in_missing_folder(tmp_path, capsys):
    path = make_example(tmp_path)
    assert main(["check", str(path), "--figure", str(tmp_path / "absent" / "f.png")]) == 1
    assert "impossible d'écrire la figure" in capsys.readouterr().err


def test_cli_latin1_yaml(tmp_path, capsys):
    path = make_example(tmp_path)
    path.write_bytes(("# réglages\n" + path.read_text(encoding="utf-8")).encode("latin-1", "replace"))
    assert main(["check", str(path)]) == 2
    assert "UTF-8" in capsys.readouterr().err
