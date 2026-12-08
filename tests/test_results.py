import numpy as np
import pytest

from esmda.cli import main
from esmda.config import load_config
from esmda.results import ResultsError, load, summary
from esmda.workflow import run

from test_workflow import ROOT, make_example


@pytest.fixture
def finished(tmp_path):
    path = make_example(tmp_path)
    cfg = load_config(path)
    run(cfg)
    return path, cfg


def test_results_figures_and_summary(finished, capsys):
    path, cfg = finished
    truth = path.parent / "mesures" / "parametres_vrais.npy"
    assert main(["results", str(path), "--verite", str(truth)]) == 0
    out = capsys.readouterr().out
    root = cfg["esmda"]["dossier"]
    assert (root / "resultats_parametres.png").stat().st_size > 0
    assert (root / "resultats_sorties.png").stat().st_size > 0
    for name in ("temperature_surface", "conductivite", "thermocouple_1", "thermocouple_arriere"):
        assert name in out
    assert "vérité dans la bande" in out


def test_results_without_truth(finished, capsys):
    path, _ = finished
    assert main(["results", str(path)]) == 0
    assert "vérité" not in capsys.readouterr().out


def test_posterior_fits_better_than_prior(finished):
    _, cfg = finished
    text = summary(cfg, load(cfg))
    for line in text.splitlines():
        if "->" in line:
            prior, post = (float(x.split()[-1]) for x in line.split("->"))
            assert post < prior


def test_truth_with_wrong_size(finished, tmp_path):
    _, cfg = finished
    bad = tmp_path / "faux.npy"
    np.save(bad, np.ones(10))
    with pytest.raises(ResultsError, match="10 valeurs, 626 attendues"):
        load(cfg, bad)


def test_results_before_run(tmp_path, capsys):
    path = make_example(tmp_path)
    assert main(["results", str(path)]) == 1
    assert "Lancez d'abord `esmda run`" in capsys.readouterr().err


def test_results_of_unfinished_run(finished):
    _, cfg = finished
    state = cfg["esmda"]["dossier"] / "etat.json"
    state.write_text(state.read_text(encoding="utf-8").replace('"posterior_simule": true', '"posterior_simule": false'),
                     encoding="utf-8")
    with pytest.raises(ResultsError, match="pas terminée"):
        load(cfg)


def test_example_truth_file_matches_example_prior():
    cfg = load_config(ROOT / "exemple" / "config.yaml")
    assert np.load(ROOT / "exemple" / "mesures" / "parametres_vrais.npy").size == cfg["prior"].size
