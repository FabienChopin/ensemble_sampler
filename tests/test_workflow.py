"""`esmda run` de bout en bout, avec le simulateur jouet de l'exemple comme code de calcul."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import make_example, npy_files, set_commands
from generer_donnees import generate
from simulateur_jouet import simulate

from esmda.cli import main
from esmda.config import load_calcul, load_config
from esmda.core import esmda_update
from esmda.report import _hist, _reduction, _zoom, xi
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
    assert "[concatener]" not in capfd.readouterr().out
    assert main(["results", rel, "--verite", str(path.parent / "mesures/parametres_vrais.npz")]) == 0
    out = capfd.readouterr().out
    assert "Courbes (temperature_surface, conductivite) : voir la figure" in out and "largeur" not in out
    assert (path.parent / "resultats" / "resultats_sorties.png").exists()
    assert not (path.parent / "resultats" / "resultats_correlations.png").exists()      # pas de scalaires


def test_files_match_an_in_memory_loop(tmp_path):
    """Le pilotage par fichiers donne exactement le même résultat qu'une boucle en mémoire."""
    path = make_example(tmp_path)
    root = run_example(path)
    cfg = load_config(path)
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["sorties"]
    m = prior.sample_m(s["membres"], np.random.default_rng([s["graine"], 0]))
    for k in range(s["iterations"] + 1):
        assert np.array_equal(np.load(root / f"iteration_{k}" / "m.npy"), m)
        d = obs.d_from_sorties(simulate(prior.to_physical(m), s["membres"]), s["membres"])
        if k < s["iterations"]:
            m = esmda_update(m, d, obs.d_obs, obs.C_D, s["iterations"], np.random.default_rng([s["graine"], k + 1]))
    np.testing.assert_allclose(np.load(root / f"iteration_{s['iterations']}" / "d.npy"), d)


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
                 'python3 simulateur_jouet.py "$DOSSIER" && mv "$DOSSIER/sorties.npz" "$DOSSIER/brut.npz"'
                 ' && echo "$ITERATION $MEMBRES $ITERATIONS" >> journal.txt',
                 'python3 -c "import numpy as np, sys; np.savez(sys.argv[1] + \'/sorties.npz\', '
                 '**np.load(sys.argv[1] + \'/brut.npz\'))" "$DOSSIER"')
    run_example(path)
    assert (path.parent / "journal.txt").read_text().splitlines() == ["0 60 1", "1 60 1"]


def test_missing_or_invalid_outputs_are_recomputed(tmp_path):
    path = make_example(tmp_path, iterations=1)
    set_commands(path, "true")
    with pytest.raises(RunError, match="sorties.npz est absent"):
        run_example(path)
    set_commands(path, 'python3 -c "import numpy as np; np.savez(\'$DOSSIER/sorties.npz\', thermocouple_1=0)"')
    with pytest.raises(RunError, match="« temperature_de_surface » manquant"):
        run_example(path)
    assert (path.parent / "resultats" / "iteration_0" / "sorties.invalide.npz").exists()
    (path.parent / "resultats" / "iteration_0" / "sorties.npz").write_bytes(b"PK tronque")   # fichier coupé
    with pytest.raises(RunError, match="Itération 0"):
        run_example(path)
    set_commands(path, 'python3 simulateur_jouet.py "$DOSSIER"')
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


def test_member_folders_kept_for_the_last_iteration_only(tmp_path):
    root = run_example(make_example(tmp_path, membres=5))
    assert [k for k in range(3) if (root / f"iteration_{k}" / "membres").exists()] == [2]
    assert sorted(p.name for p in (root / "iteration_2" / "membres").iterdir()) == \
        [f"membre_{i:04d}" for i in range(5)]


def test_finished_member_not_recomputed(tmp_path):
    """Reprise après coupure : membre fini gardé, membre interrompu refait dans un dossier vidé."""
    path = make_example(tmp_path, membres=2)
    run_example(path)
    folder = path.parent / "resultats" / "iteration_2"
    script = path.parent / "adaptateur" / "calculer_membre.sh"
    fini, coupe = folder / "membres" / "membre_0000", folder / "membres" / "membre_0001"
    (fini / "temoin").touch()
    (coupe / "temoin").touch()
    (coupe / "thermo1d.log").write_text("thermo1d — lecture de thermo1d.dat\n")    # journal coupé
    csv = (coupe / "sondes.csv").read_text()
    (coupe / "sondes.csv").write_text("x")
    for i in (0, 1):
        subprocess.run(["bash", str(script), str(folder), str(i)], check=True,
                       env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin"})
    assert (fini / "temoin").exists() and not (coupe / "temoin").exists()
    assert (coupe / "sondes.csv").read_text() == csv


def test_thermo1d_rejects_an_incomplete_input(tmp_path):
    (tmp_path / "jeu.dat").write_text("EPAISSEUR 0.01\nFIN\n")
    thermo1d = make_example(tmp_path).parent / "code_jouet" / "thermo1d"
    r = subprocess.run([sys.executable, str(thermo1d), "jeu.dat"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 2 and "absent(s) : CAPACITE, TEMPS_FINAL" in r.stdout
    assert not (tmp_path / "sondes.csv").exists()


LAYER = {"abscisse": "temperature", "loi": "normale", "noyau": "gaussien", "longueur_correlation": 400.0,
         "bande": {"reference": "references/conductivite.txt", "ecart": 1.0}}
RHO_C = {"loi": "uniforme", "bande": {"entre": [1.0e6, 4.0e6]}}


def test_any_parameters(tmp_path):
    """Scalaires et courbes, lois au choix, noms libres, sans rien changer au package."""
    params = {"conductivite_a": LAYER, "capacite_thermique": RHO_C, "conductivite_b": LAYER}
    path = make_example(tmp_path, lambda r: r.update(parametres=params))
    generate(path, seed=1)                                        # mesures et vérité pour CES paramètres
    root = run_example(path)
    with np.load(root / "iteration_2" / "parametres.npz") as f:
        assert set(params) <= set(f) and f["capacite_thermique"].shape == (60,)
        assert 1.0e6 <= f["capacite_thermique"].min() and f["capacite_thermique"].max() <= 4.0e6
    assert main(["results", str(path), "--verite", str(path.parent / "mesures/parametres_vrais.npz")]) == 0


def test_check_figure_with_many_series(tmp_path, capfd, recwarn):
    def many(raw):                                                # 50 séries : légende supprimée
        first = next(iter(raw["sorties"].values()))
        raw["sorties"] = {f"capteur_{i}": dict(first) for i in range(50)}
    path = make_example(tmp_path, edit=many)
    assert main(["check", str(path)]) == 0
    assert "capteur_49" in capfd.readouterr().out                 # les noms restent dans le résumé texte
    assert not [w for w in recwarn if "layout" in str(w.message).lower()]


@pytest.mark.parametrize("sortie, mesure, sortie_npz", [
    ("y: {mesures: mesure.txt, sigma: 1.0}", "0.0 -1.2\n",                  # courbe d'un point (abscisse 0)
     "y=x[:, None], **{'y.abscisse': np.array([0.0])}"),
    ("y: {valeur: -1.2, sigma: 1.0}", None, "y=x"),                           # mesure scalaire, (Ne,) sans abscisse
])
def test_results_with_a_scalar_output(tmp_path, capfd, sortie, mesure, sortie_npz):
    """Sortie d'un seul point (une valeur par calcul) : histogrammes au lieu de bandes ;
    prior en moyenne / écart-type."""
    ex = tmp_path / "scalaire"
    ex.mkdir()
    (ex / "config.yaml").write_text(
        "parametres:\n  x: {loi: normale, bande: {moyenne: 1.0, ecart_type: 1.0}}\n"
        f"sorties:\n  {sortie}\n"
        "esmda: {membres: 50, iterations: 2, graine: 1, dossier: resultats}\n", encoding="utf-8")
    if mesure:
        (ex / "mesure.txt").write_text(mesure, encoding="utf-8")
    (ex / "modele.py").write_text(
        "import sys, numpy as np\n"
        "d = sys.argv[1]\n"
        "x = np.load(d + '/parametres.npz')['x']\n"
        f"np.savez(d + '/sorties.npz', {sortie_npz})\n", encoding="utf-8")
    set_commands(ex / "config.yaml", 'python3 modele.py "$DOSSIER"')
    assert main(["check", str(ex / "config.yaml")]) == 0
    out = capfd.readouterr().out
    assert "moyenne 1, écart-type 1" in out
    assert ("1 mesure, en 0, sigma = 1" if mesure else "scalaire, valeur -1.2, sigma = 1") in out
    assert main(["run", str(ex / "config.yaml")]) == 0
    assert main(["results", str(ex / "config.yaml")]) == 0
    assert (ex / "resultats" / "resultats_sorties.png").exists()


def test_results_summarises_scalar_parameters(tmp_path, capfd):
    """Prior -> posterior en moyenne ± écart-type [bande à 95 %], vérité, corrélations du posterior,
    nuages de points 2 à 2 ; chiffres identiques à ceux calculés sur les membres."""
    ex = tmp_path / "scalaires"
    ex.mkdir()
    (ex / "config.yaml").write_text(
        "parametres:\n  a: {loi: normale, bande: {moyenne: 0.0, ecart_type: 1.0}}\n"
        "  b: {loi: uniforme, bande: {entre: [0.0, 2.0]}}\n"
        "sorties:\n  y: {valeur: 1.5, sigma: 0.1}\n"
        "esmda: {membres: 200, iterations: 2, graine: 1, dossier: resultats}\n", encoding="utf-8")
    (ex / "modele.py").write_text(
        "import sys, numpy as np\n"
        "p = np.load(sys.argv[1] + '/parametres.npz')\n"
        "np.savez(sys.argv[1] + '/sorties.npz', y=p['a'] + p['b'])\n", encoding="utf-8")
    np.savez(ex / "vrai.npz", a=0.5, b=5.0)
    set_commands(ex / "config.yaml", 'python3 modele.py "$DOSSIER"')
    assert main(["run", str(ex / "config.yaml")]) == 0
    capfd.readouterr()
    assert main(["results", str(ex / "config.yaml"), "--verite", str(ex / "vrai.npz")]) == 0
    out = capfd.readouterr().out
    Q = np.load(ex / "resultats" / "iteration_2" / "parametres.npz")
    lo, hi = np.percentile(Q["a"], [2.5, 97.5])
    assert f"{Q['a'].mean():+.3g} ± {Q['a'].std(ddof=1):.3g} [{lo:.3g} ; {hi:.3g}]" in out
    assert "vérité 0.5 (dans la bande)" in out and "vérité 5 (HORS de la bande)" in out
    assert f"{xi(Q['a'], Q['b']):7.2f}" in out and "Dépendances du posterior" in out
    assert (ex / "resultats" / "resultats_correlations.png").exists()


def test_chatterjee_xi():
    """Fonction exacte, y constant, et même résultat que scipy.stats.chatterjeexi (ex aequo compris)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    assert xi(x, 2 * x + 1) == pytest.approx(1 - 3 / 201)        # fonction exacte : 1 - 3/(n+1)
    assert np.isnan(xi(x, np.ones(200)))                            # y constant : non défini, sans avertissement
    stats = pytest.importorskip("scipy.stats")
    if hasattr(stats, "chatterjeexi"):
        y = np.round(rng.standard_normal(200), 1)                   # beaucoup d'ex aequo en y
        assert xi(x, y) == pytest.approx(stats.chatterjeexi(x, y).statistic, rel=1e-12)


@pytest.mark.parametrize("law, scale", [("lognormale", "log"), ("normale", "linear"), ("uniforme", "linear")])
def test_scalar_histogram_scale_follows_the_law(law, scale):
    """Loi lognormale : axe log et classes régulières en log ; les autres lois : axe linéaire."""
    plt = pytest.importorskip("matplotlib.pyplot")
    p = type("P", (), {"law": law})()
    v = np.exp(np.random.default_rng(0).standard_normal(500))
    fig, ax = plt.subplots()
    _hist(ax, p, [(v, {}), (v[:100], {})])
    assert ax.get_xscale() == scale
    plt.close(fig)


@pytest.mark.parametrize("log", [False, True])
def test_zoom_bounds_the_posterior(log):
    v = np.array([2.0, 4.0, 8.0])
    lo, hi = _zoom(v, log)
    if log:
        np.testing.assert_allclose([lo, hi], [2 / 4 ** 0.05, 8 * 4 ** 0.05])
    else:
        np.testing.assert_allclose([lo, hi], [1.7, 8.3])
    assert _zoom(np.full(3, 5.0)) == (4.75, 5.25)                # posterior réduit à un point


def test_window_fits_the_screen():
    assert _reduction((1000, 500), (1920, 1080)) == 1.0                  # tient déjà : inchangée
    assert _reduction((1320, 2310), (1920, 1080)) == pytest.approx(0.8 * 1080 / 2310)


def test_afficher_without_screen(tmp_path, capfd, monkeypatch, recwarn):
    """Sans écran graphique : un message, les figures quand même enregistrées, aucune fenêtre ni avertissement."""
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("MPLBACKEND", "agg")
    path = make_example(tmp_path)
    assert main(["check", str(path), "--afficher"]) == 0
    assert "pas d'écran graphique" in capfd.readouterr().out and (path.parent / "esmda_check.png").exists()
    import matplotlib.pyplot as plt
    assert not plt.get_fignums() and not [w for w in recwarn if "non-interactive" in str(w.message)]


def test_truth_shapes(tmp_path, capfd):
    """Vérité scalaire enregistrée en (1,) : acceptée ; mauvaise taille : erreur claire, pas de trace Python."""
    ex = tmp_path / "v"
    ex.mkdir()
    (ex / "config.yaml").write_text(
        "parametres:\n  a: {loi: normale, bande: {moyenne: 0.0, ecart_type: 1.0}}\n"
        "sorties:\n  y: {valeur: 0.5, sigma: 0.1}\n"
        "esmda: {membres: 20, iterations: 1, graine: 1, dossier: resultats}\n", encoding="utf-8")
    (ex / "modele.py").write_text("import sys, numpy as np\np = np.load(sys.argv[1] + '/parametres.npz')\n"
                                  "np.savez(sys.argv[1] + '/sorties.npz', y=p['a'])\n", encoding="utf-8")
    set_commands(ex / "config.yaml", 'python3 modele.py "$DOSSIER"')
    assert main(["run", str(ex / "config.yaml")]) == 0
    np.savez(ex / "v1.npz", a=np.array([0.5]))
    capfd.readouterr()
    assert main(["results", str(ex / "config.yaml"), "--verite", str(ex / "v1.npz")]) == 0
    assert "vérité 0.5" in capfd.readouterr().out
    np.savez(ex / "v2.npz", a=np.array([0.5, 0.6]))
    assert main(["results", str(ex / "config.yaml"), "--verite", str(ex / "v2.npz")]) != 0
    assert "« a » : 2 valeur(s), 1 attendue(s)" in capfd.readouterr().err


def test_resume_when_killed_before_the_config_copy(tmp_path):
    """Arrêt brutal juste après l'empreinte : la relance reprend (et recopie config.yaml)."""
    path = make_example(tmp_path, iterations=1, membres=10)
    cfg = load_config(path)
    root = cfg["esmda"]["dossier"]
    run(cfg, load_calcul(path.parent / "calcul.yaml"))
    (root / "config.yaml").unlink()
    run(load_config(path), load_calcul(path.parent / "calcul.yaml"))
    assert (root / "config.yaml").exists()


def test_generer_donnees_per_measurement_sigma_and_scalar(tmp_path):
    def edit(r):
        r["sorties"]["thermocouple_1"]["sigma"] = "derniere_colonne"
        r["sorties"]["flux"] = {"valeur": 1.0, "sigma": 0.5}
    path = make_example(tmp_path, edit)
    generate(path, seed=1)
    data = np.loadtxt(path.parent / "mesures" / "thermocouple_1.txt")
    assert data.shape[1] == 3 and np.all(data[:, 2] > 0)
    o = load_config(path)["sorties"]
    assert o.series[1].sigma.tolist() == data[:, 2].tolist() and o.series[-1].values.tolist() == [1.0]
