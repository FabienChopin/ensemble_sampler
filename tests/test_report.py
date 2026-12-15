"""`esmda check` et `esmda results` : chiffres affichés, vérité, cas limites des figures, et les
petits calculs derrière les figures."""
import re
import sys

import numpy as np
import pytest
from conftest import cas

from esmda.cli import main
from esmda.prior import Parameter
from esmda.report import _band, _hist, _reduction, _zoom, xi

PORO = "  porosite: {loi: normale, bande: {entre: [0.0, 1.0]}}\n"
Y_SCALAIRE = "  y: {valeur: 0.5, sigma: 0.1}\n"
Y_EGAL_PORO = "np.savez(d + '/sorties.npz', y=p['porosite'])"
COURBE = ("  k: {abscisse: t, loi: lognormale, bande: {entre: [1.0, 2.0]}, noyau: gaussien,"
          " longueur_correlation: 1.0}\n")
HORS = "HORS"                  # marque d'une vérité hors de la bande à 95 % du posterior


@pytest.fixture(scope="module")
def inversion_finie(tmp_path_factory):
    """Un scalaire « porosite » (prior [0 ; 1]), mesuré à 0,5 ± 0,1 ; 10 membres, 2 itérations.
    Calculée une fois ; les tests n'écrivent rien dans son dossier (vérités dans leur tmp_path)."""
    path = cas(tmp_path_factory.mktemp("finie"), PORO, Y_SCALAIRE, Y_EGAL_PORO)
    assert main(["run", str(path)]) == 0
    return path


@pytest.fixture(scope="module")
def inversion_courbe(tmp_path_factory):
    """Une courbe « k » sur 3 points, une sortie courbe ; 1 itération. Lue seulement."""
    path = cas(tmp_path_factory.mktemp("courbe"), COURBE, "  y: {mesures: y.txt, sigma: 0.1}\n",
               "np.savez(d + '/sorties.npz', y=p['k'], **{'y.abscisse': p['k.abscisse']})",
               abscisses="  t: {debut: 0.0, fin: 2.0, points: 3}\n", fichiers={"y.txt": "0.5 1.4\n1.5 1.6\n"},
               iterations=1)
    assert main(["run", str(path)]) == 0
    return path


def posterior(inversion):
    with np.load(inversion.parent / "resultats" / "iteration_2" / "parametres.npz") as f:
        return f["porosite"]


def nombres(ligne):
    return [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d*)?(?:e[-+]?\d+)?", ligne)]


def test_results_refused_before_the_run(tmp_path, capfd):
    path = cas(tmp_path, PORO, Y_SCALAIRE, Y_EGAL_PORO)

    assert main(["results", str(path)]) == 1

    err = capfd.readouterr().err
    assert "resultats" in err and "Traceback" not in err


@pytest.mark.parametrize("k, position", [(0, 0), (2, 4)], ids=["prior", "posterior"])
def test_results_prints_mean_std_and_95_percent_band_of_each_scalar(inversion_finie, capfd, k, position):
    """Ligne de « porosite » : moyenne, écart-type, 2,5 % et 97,5 % du prior, puis du posterior.
    Tolérance 5e-3 : nombres affichés avec 3 chiffres significatifs."""
    with np.load(inversion_finie.parent / "resultats" / f"iteration_{k}" / "parametres.npz") as f:
        a = f["porosite"]
    attendu = [a.mean(), a.std(ddof=1), *np.percentile(a, [2.5, 97.5])]

    assert main(["results", str(inversion_finie)]) == 0

    ligne = [ln for ln in capfd.readouterr().out.splitlines() if ln.lstrip().startswith("porosite ")][0]
    assert nombres(ligne)[position:position + 4] == pytest.approx(attendu, rel=5e-3, abs=1e-3)


def test_results_refused_when_the_posterior_was_not_computed(tmp_path, capfd):
    """Arrêt pendant le calcul du posterior : toutes les mises à jour sont faites, pas le posterior."""
    path = cas(tmp_path, PORO, Y_SCALAIRE, Y_EGAL_PORO)
    (path.parent / "calcul.yaml").write_text("commandes: ['[ \"$ITERATION\" -lt 2 ]', 'python3 modele.py \"$DOSSIER\"']\n")
    assert main(["run", str(path)]) == 1
    capfd.readouterr()

    assert main(["results", str(path)]) == 1

    err = capfd.readouterr().err
    assert "esmda run" in err and "Traceback" not in err            # ce qu'il faut faire


def test_truth_inside_the_posterior_band_is_not_flagged(inversion_finie, tmp_path, capfd):
    np.savez(tmp_path / "vrai.npz", porosite=np.median(posterior(inversion_finie)))

    assert main(["results", str(inversion_finie), "--verite", str(tmp_path / "vrai.npz")]) == 0

    assert HORS not in capfd.readouterr().out


def test_truth_inside_the_prior_band_but_outside_the_posterior_band_is_flagged(inversion_finie, tmp_path, capfd):
    """La bande jugée est celle du posterior, pas celle du prior."""
    with np.load(inversion_finie.parent / "resultats" / "iteration_0" / "parametres.npz") as f:
        haut_prior = np.percentile(f["porosite"], 97.5)
    haut_post = np.percentile(posterior(inversion_finie), 97.5)
    verite = (haut_post + haut_prior) / 2           # dans la bande du prior, au-dessus de celle du posterior
    np.savez(tmp_path / "vrai.npz", porosite=verite)

    assert main(["results", str(inversion_finie), "--verite", str(tmp_path / "vrai.npz")]) == 0

    assert HORS in capfd.readouterr().out


def test_truth_saved_as_a_one_value_array_is_accepted(inversion_finie, tmp_path):
    np.savez(tmp_path / "vrai.npz", porosite=np.array([0.5]))

    assert main(["results", str(inversion_finie), "--verite", str(tmp_path / "vrai.npz")]) == 0


@pytest.mark.parametrize("contenu, faits", [
    ({"porosite": np.array([0.5, 0.6])}, ["porosite", "2 valeur"]),
    ({"autre": 0.5}, ["porosite"]),
], ids=["wrong size", "missing parameter"])
def test_bad_truth_file_refused(inversion_finie, tmp_path, capfd, contenu, faits):
    np.savez(tmp_path / "vrai.npz", **contenu)

    assert main(["results", str(inversion_finie), "--verite", str(tmp_path / "vrai.npz")]) == 1

    err = capfd.readouterr().err.replace(str(tmp_path), "")
    assert [f for f in faits if f not in err] == [] and "Traceback" not in err


def test_wrong_size_truth_for_a_curve_refused(inversion_courbe, tmp_path, capfd):
    np.savez(tmp_path / "vrai.npz", k=np.array([1.5, 1.5]))

    assert main(["results", str(inversion_courbe), "--verite", str(tmp_path / "vrai.npz")]) == 1

    err = capfd.readouterr().err
    assert "« k »" in err and "Traceback" not in err


def test_missing_truth_file_refused(inversion_finie, tmp_path, capfd):
    assert main(["results", str(inversion_finie), "--verite", str(tmp_path / "absent.npz")]) == 1

    err = capfd.readouterr().err
    assert "absent.npz" in err and "Traceback" not in err


def test_results_with_curves_and_truth_succeeds(inversion_courbe, tmp_path, capfd):
    np.savez(tmp_path / "vrai.npz", k=np.array([1.4, 1.5, 1.6]))

    assert main(["results", str(inversion_courbe), "--verite", str(tmp_path / "vrai.npz")]) == 0

    assert "Traceback" not in capfd.readouterr().err


def test_results_with_a_one_point_output_curve_succeeds(tmp_path, capfd):
    """Sortie calculée en un seul point (une valeur par calcul, avec abscisse)."""
    path = cas(tmp_path, PORO, "  y: {mesures: y.txt, sigma: 1.0}\n",
               "np.savez(d + '/sorties.npz', y=p['porosite'][:, None], **{'y.abscisse': np.array([0.0])})",
               fichiers={"y.txt": "0.0 0.5\n"}, iterations=1)
    assert main(["run", str(path)]) == 0

    assert main(["results", str(path)]) == 0

    assert "Traceback" not in capfd.readouterr().err


def test_check_reports_the_problem_size(tmp_path, capfd):
    """Un scalaire et une courbe de 11 points (Nm = 12), 2 mesures et une scalaire (Nd = 3) ;
    10 membres, 2 itérations : 30 calculs."""
    path = cas(tmp_path, PORO + COURBE, "  y: {mesures: y.txt, sigma: 1.0}\n  z: {valeur: 3.0, sigma: 0.5}\n", "",
               abscisses="  t: {debut: 0.0, fin: 10.0, points: 11}\n", fichiers={"y.txt": "1 0.5\n2 0.7\n"})

    assert main(["check", str(path)]) == 0

    out = capfd.readouterr().out
    assert re.search(r"\b12\b[^\n]*\(Nm\)", out) and re.search(r"\b3\b[^\n]*\(Nd\)", out)
    assert re.search(r"\b30 calculs\b", out)


SIX = """  s1: {loi: normale, bande: {entre: [0, 1]}}
  s2: {loi: normale, bande: {entre: [0, 1]}}
  s3: {loi: normale, bande: {entre: [0, 1]}}
  s4: {loi: normale, bande: {entre: [0, 1]}}
  s5: {loi: normale, bande: {entre: [0, 1]}}
  s6: {loi: normale, bande: {entre: [0, 1]}}
"""
SEPT = SIX + "  s7: {loi: normale, bande: {entre: [0, 1]}}\n"


@pytest.mark.parametrize("parametres, figure", [(SIX, True), (SEPT, False)], ids=["6 scalars", "7 scalars"])
def test_dependence_figure_up_to_six_scalars(tmp_path, parametres, figure):
    path = cas(tmp_path, parametres, Y_SCALAIRE, "np.savez(d + '/sorties.npz', y=p['s1'])", iterations=1)
    assert main(["run", str(path)]) == 0

    assert main(["results", str(path)]) == 0

    assert (path.parent / "resultats" / "resultats_correlations.png").exists() == figure


def test_results_prints_the_posterior_dependence_of_each_pair(tmp_path, capfd):
    """Deux scalaires : ξ(a -> b) et ξ(b -> a) du posterior, ξ étant vérifié par ailleurs
    (test_xi_of_a_monotone_function)."""
    path = cas(tmp_path, "  a: {loi: normale, bande: {entre: [0, 1]}}\n  b: {loi: normale, bande: {entre: [0, 1]}}\n",
               Y_SCALAIRE, "np.savez(d + '/sorties.npz', y=p['a'] + p['b'])", membres=30, iterations=1)
    assert main(["run", str(path)]) == 0
    with np.load(path.parent / "resultats" / "iteration_1" / "parametres.npz") as f:
        a, b = f["a"], f["b"]
    capfd.readouterr()

    assert main(["results", str(path)]) == 0

    out = capfd.readouterr().out
    assert re.search(rf"\(1\) a\b[^\n]* {xi(a, b):.2f}$", out, re.M)            # ligne a, colonne b
    assert re.search(rf"\(2\) b\b[^\n]* {xi(b, a):.2f}\b", out, re.M)           # ligne b, colonne a


def test_without_matplotlib_summaries_but_no_figure(tmp_path, capfd, monkeypatch):
    """matplotlib est optionnel : sans lui, check et results réussissent, et aucune figure."""
    path = cas(tmp_path, PORO, Y_SCALAIRE, Y_EGAL_PORO, iterations=1)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    assert main(["check", str(path)]) == 0
    assert main(["run", str(path)]) == 0
    assert main(["results", str(path)]) == 0

    assert list(tmp_path.rglob("*.png")) == []
    assert "matplotlib" in capfd.readouterr().out


def test_afficher_without_a_screen_saves_the_figure_and_opens_no_window(tmp_path, capfd):
    """--afficher sans écran graphique (ssh sans -X) : un message, la figure enregistrée, aucune
    fenêtre, jamais d'attente."""
    plt = pytest.importorskip("matplotlib.pyplot")
    path = cas(tmp_path, PORO, Y_SCALAIRE, Y_EGAL_PORO)

    assert main(["check", str(path), "--afficher"]) == 0

    assert (path.parent / "esmda_check.png").is_file() and plt.get_fignums() == []
    assert "--afficher" in capfd.readouterr().out


# ---------------- calculs derrière les figures et les résumés ----------------

@pytest.mark.parametrize("y", [np.arange(20.0), -np.arange(20.0) ** 3], ids=["increasing", "decreasing"])
def test_xi_of_a_monotone_function(y):
    """Chatterjee (2021) : sans ex aequo, y fonction monotone de x donne ξ = 1 - 3/(n + 1)."""
    x = np.random.default_rng(0).permutation(20)

    assert xi(x.astype(float), y[x]) == pytest.approx(1 - 3 / 21, rel=1e-12)


def test_band_is_the_central_95_percent_and_the_median():
    """Sur 0, 1, …, 100, les centiles 2,5 / 50 / 97,5 valent 2,5 / 50 / 97,5."""
    np.testing.assert_allclose(_band(np.arange(101.0)), [2.5, 50.0, 97.5], rtol=1e-12)


def test_xi_of_a_constant_is_undefined():
    assert np.isnan(xi(np.arange(10.0), np.ones(10)))


@pytest.mark.parametrize("v, log", [
    (np.array([0.2, 3.0, 10.0]), False),
    (np.array([1.0, 100.0]), True),
    (np.array([4.0, 4.0]), False),
    (np.array([0.0, 0.0]), False),
], ids=["linear", "log", "constant", "zero"])
def test_zoom_contains_the_posterior_with_a_nonzero_width(v, log):
    lo, hi = _zoom(v, log)

    assert lo < v.min() <= v.max() < hi


@pytest.mark.parametrize("figure, ecran", [((1000, 500), (1920, 1080)), ((3000, 500), (1920, 1080)),
                                           ((500, 3000), (1920, 1080))], ids=["fits", "too wide", "too tall"])
def test_window_reduction_fits_the_screen_and_never_enlarges(figure, ecran):
    f = _reduction(figure, ecran)

    assert f <= 1.0 and figure[0] * f <= ecran[0] and figure[1] * f <= ecran[1]


def test_window_reduction_keeps_a_figure_that_already_fits():
    assert _reduction((1000, 500), (1920, 1080)) == 1.0


@pytest.mark.parametrize("law, echelle", [("lognormale", "log"), ("normale", "linear"), ("uniforme", "linear")],
                         ids=["lognormal", "normal", "uniform"])
def test_scalar_histogram_axis_scale_follows_the_law(law, echelle):
    """Une loi lognormale est tirée en log : son histogramme est en échelle log."""
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = plt.subplots()

    _hist(ax, Parameter("x", law, 1.0, 10.0), [(np.array([1.0, 2.0, 5.0]), {})])

    obtenu = ax.get_xscale()
    plt.close(fig)
    assert obtenu == echelle
