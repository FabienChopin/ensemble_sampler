"""`esmda check` and `esmda results`: printed numbers, truth, figure limits.

Also the small computations behind the figures.
"""

import re
import sys

import numpy as np
import pytest
from conftest import make_case

from esmda.cli import main
from esmda.prior import Parameter
from esmda.report import _band, _hist, _shrink_factor, _zoom, xi

PORO = "  porosite: {loi: normale, bande: {entre: [0.0, 1.0]}}\n"
Y_SCALAR = "  y: {valeur: 0.5, sigma: 0.1}\n"
Y_EQUALS_PORO = "np.savez(d + '/sorties.npz', y=p['porosite'])"
CURVE = (
    "  k: {abscisse: t, loi: lognormale, bande: {entre: [1.0, 2.0]}, "
    "noyau: gaussien, longueur_correlation: 1.0}\n"
)
OUTSIDE = "HORS"  # mark of a truth outside the posterior 95% band


@pytest.fixture(scope="module")
def finished_inversion(tmp_path_factory):
    """Return a scalar « porosite » (prior [0; 1]), measured at 0.5 ± 0.1.

    10 members, 2 iterations. Run once; the tests write nothing in its
    folder (truths in their own tmp_path).
    """
    path = make_case(
        tmp_path_factory.mktemp("finie"), PORO, Y_SCALAR, Y_EQUALS_PORO
    )
    assert main(["run", str(path)]) == 0
    return path


@pytest.fixture(scope="module")
def curve_inversion(tmp_path_factory):
    """Return a curve « k » on 3 points, an output curve; 1 iteration.

    Read only.
    """
    path = make_case(
        tmp_path_factory.mktemp("courbe"),
        CURVE,
        "  y: {mesures: y.txt, sigma: 0.1}\n",
        "np.savez(d + '/sorties.npz', y=p['k'], "
        "**{'y.abscisse': p['k.abscisse']})",
        abscissas="  t: {debut: 0.0, fin: 2.0, points: 3}\n",
        files={"y.txt": "0.5 1.4\n1.5 1.6\n"},
        iterations=1,
    )
    assert main(["run", str(path)]) == 0
    return path


def iteration_parameters(inversion, k):
    """Return the path of parametres.npz of iteration k."""
    return inversion.parent / "resultats" / f"iteration_{k}" / "parametres.npz"


def posterior(inversion):
    """Return the posterior porosite."""
    with np.load(iteration_parameters(inversion, 2)) as f:
        return f["porosite"]


def numbers(line):
    """Return the numbers of a printed line."""
    pattern = r"[-+]?\d+(?:\.\d*)?(?:e[-+]?\d+)?"
    return [float(v) for v in re.findall(pattern, line)]


def test_results_refused_before_the_run(tmp_path, capfd):
    path = make_case(tmp_path, PORO, Y_SCALAR, Y_EQUALS_PORO)

    assert main(["results", str(path)]) == 1

    err = capfd.readouterr().err
    assert "resultats" in err and "Traceback" not in err


@pytest.mark.parametrize(
    "k, position", [(0, 0), (2, 4)], ids=["prior", "posterior"]
)
def test_results_prints_mean_std_and_95_percent_band_of_each_scalar(
    finished_inversion, capfd, k, position
):
    """Line of « porosite »: mean, std, 2.5% and 97.5% of prior, posterior.

    Tolerance 5e-3: numbers printed with 3 significant digits.
    """
    with np.load(iteration_parameters(finished_inversion, k)) as f:
        a = f["porosite"]
    expected = [a.mean(), a.std(ddof=1), *np.percentile(a, [2.5, 97.5])]

    assert main(["results", str(finished_inversion)]) == 0

    line = [
        ln
        for ln in capfd.readouterr().out.splitlines()
        if ln.lstrip().startswith("porosite ")
    ][0]
    assert numbers(line)[position : position + 4] == pytest.approx(
        expected, rel=5e-3, abs=1e-3
    )


def test_results_refused_when_the_posterior_was_not_computed(tmp_path, capfd):
    """Stopped while computing the posterior.

    All the updates are done, not the posterior.
    """
    path = make_case(tmp_path, PORO, Y_SCALAR, Y_EQUALS_PORO)
    (path.parent / "calcul.yaml").write_text(
        "commandes: ['[ \"$ITERATION\" -lt 2 ]', "
        "'python3 modele.py \"$DOSSIER\"']\n"
    )
    assert main(["run", str(path)]) == 1
    capfd.readouterr()

    assert main(["results", str(path)]) == 1

    err = capfd.readouterr().err
    # What to do.
    assert "esmda run" in err and "Traceback" not in err


def test_truth_inside_the_posterior_band_is_not_flagged(
    finished_inversion, tmp_path, capfd
):
    truth = tmp_path / "vrai.npz"
    np.savez(truth, porosite=np.median(posterior(finished_inversion)))

    args = ["results", str(finished_inversion), "--verite", str(truth)]
    assert main(args) == 0

    assert OUTSIDE not in capfd.readouterr().out


def test_truth_inside_the_prior_band_but_outside_the_posterior_is_flagged(
    finished_inversion, tmp_path, capfd
):
    """The band judged is the posterior one, not the prior one."""
    with np.load(iteration_parameters(finished_inversion, 0)) as f:
        prior_high = np.percentile(f["porosite"], 97.5)
    post_high = np.percentile(posterior(finished_inversion), 97.5)
    # Inside the prior band, above the posterior band.
    value = (post_high + prior_high) / 2
    truth = tmp_path / "vrai.npz"
    np.savez(truth, porosite=value)

    args = ["results", str(finished_inversion), "--verite", str(truth)]
    assert main(args) == 0

    assert OUTSIDE in capfd.readouterr().out


def test_truth_saved_as_a_one_value_array_is_accepted(
    finished_inversion, tmp_path
):
    truth = tmp_path / "vrai.npz"
    np.savez(truth, porosite=np.array([0.5]))

    args = ["results", str(finished_inversion), "--verite", str(truth)]
    assert main(args) == 0


@pytest.mark.parametrize(
    "content, expected",
    [
        ({"porosite": np.array([0.5, 0.6])}, ["porosite", "2 valeur"]),
        ({"autre": 0.5}, ["porosite"]),
    ],
    ids=["wrong size", "missing parameter"],
)
def test_bad_truth_file_refused(
    finished_inversion, tmp_path, capfd, content, expected
):
    truth = tmp_path / "vrai.npz"
    np.savez(truth, **content)

    args = ["results", str(finished_inversion), "--verite", str(truth)]
    assert main(args) == 1

    err = capfd.readouterr().err.replace(str(tmp_path), "")
    assert [f for f in expected if f not in err] == []
    assert "Traceback" not in err


def test_wrong_size_truth_for_a_curve_refused(
    curve_inversion, tmp_path, capfd
):
    truth = tmp_path / "vrai.npz"
    np.savez(truth, k=np.array([1.5, 1.5]))

    args = ["results", str(curve_inversion), "--verite", str(truth)]
    assert main(args) == 1

    err = capfd.readouterr().err
    assert "« k »" in err and "Traceback" not in err


def test_missing_truth_file_refused(finished_inversion, tmp_path, capfd):
    truth = tmp_path / "absent.npz"

    args = ["results", str(finished_inversion), "--verite", str(truth)]
    assert main(args) == 1

    err = capfd.readouterr().err
    assert "absent.npz" in err and "Traceback" not in err


def test_results_with_curves_and_truth_succeeds(
    curve_inversion, tmp_path, capfd
):
    truth = tmp_path / "vrai.npz"
    np.savez(truth, k=np.array([1.4, 1.5, 1.6]))

    args = ["results", str(curve_inversion), "--verite", str(truth)]
    assert main(args) == 0

    assert "Traceback" not in capfd.readouterr().err


def test_results_with_a_one_point_output_curve_succeeds(tmp_path, capfd):
    """Output computed at a single point (one value per run, with abscissa)."""
    path = make_case(
        tmp_path,
        PORO,
        "  y: {mesures: y.txt, sigma: 1.0}\n",
        "np.savez(d + '/sorties.npz', y=p['porosite'][:, None], "
        "**{'y.abscisse': np.array([0.0])})",
        files={"y.txt": "0.0 0.5\n"},
        iterations=1,
    )
    assert main(["run", str(path)]) == 0

    assert main(["results", str(path)]) == 0

    assert "Traceback" not in capfd.readouterr().err


def test_check_reports_the_problem_size(tmp_path, capfd):
    """A scalar and an 11-point curve (Nm = 12), 2 + 1 measurements (Nd = 3).

    10 members, 2 iterations: 30 runs.
    """
    path = make_case(
        tmp_path,
        PORO + CURVE,
        "  y: {mesures: y.txt, sigma: 1.0}\n  z: {valeur: 3.0, sigma: 0.5}\n",
        "",
        abscissas="  t: {debut: 0.0, fin: 10.0, points: 11}\n",
        files={"y.txt": "1 0.5\n2 0.7\n"},
    )

    assert main(["check", str(path)]) == 0

    out = capfd.readouterr().out
    assert re.search(r"\b12\b[^\n]*\(Nm\)", out)
    assert re.search(r"\b3\b[^\n]*\(Nd\)", out)
    assert re.search(r"\b30 calculs\b", out)


def test_check_lists_fixed_parameters_out_of_nm(tmp_path, capfd):
    """A fixed scalar and a fixed curve: listed, not counted in Nm."""
    path = make_case(
        tmp_path,
        PORO + "  rho: {valeur: 7800}\n  h: {valeur: h.txt}\n",
        Y_SCALAR,
        "",
        files={"h.txt": "0 10\n30 10\n31 50\n"},
    )

    assert main(["check", str(path)]) == 0

    out = capfd.readouterr().out
    assert re.search(r"\b1 valeur\b[^\n]*\(Nm\)", out)
    assert re.search(r"rho +scalaire, valeur 7800", out)
    assert re.search(r"h +courbe de 3 points, abscisse de 0 à 31", out)


def test_run_and_results_with_a_fixed_curve(tmp_path, capfd):
    """The fixed curve reaches the code unchanged at every iteration."""
    path = make_case(
        tmp_path,
        PORO + "  h: {valeur: h.txt}\n",
        Y_SCALAR,
        "assert (p['h'] == [10.0, 50.0]).all() and p['h'].shape == (10, 2)\n"
        "assert (p['h.abscisse'] == [0.0, 30.0]).all()\n" + Y_EQUALS_PORO,
        files={"h.txt": "0 10\n30 50\n"},
    )

    assert main(["run", str(path)]) == 0
    assert main(["results", str(path)]) == 0

    assert "Traceback" not in capfd.readouterr().err


SIX = """  s1: {loi: normale, bande: {entre: [0, 1]}}
  s2: {loi: normale, bande: {entre: [0, 1]}}
  s3: {loi: normale, bande: {entre: [0, 1]}}
  s4: {loi: normale, bande: {entre: [0, 1]}}
  s5: {loi: normale, bande: {entre: [0, 1]}}
  s6: {loi: normale, bande: {entre: [0, 1]}}
"""
SEVEN = SIX + "  s7: {loi: normale, bande: {entre: [0, 1]}}\n"


@pytest.mark.parametrize(
    "parameters, figure",
    [(SIX, True), (SEVEN, False)],
    ids=["6 scalars", "7 scalars"],
)
def test_dependence_figure_up_to_six_scalars(tmp_path, parameters, figure):
    path = make_case(
        tmp_path,
        parameters,
        Y_SCALAR,
        "np.savez(d + '/sorties.npz', y=p['s1'])",
        iterations=1,
    )
    assert main(["run", str(path)]) == 0

    assert main(["results", str(path)]) == 0

    png = path.parent / "resultats" / "resultats_correlations.png"
    assert png.exists() == figure


def test_results_prints_the_posterior_dependence_of_each_pair(
    tmp_path, capfd
):
    """Two scalars: ξ(a -> b) and ξ(b -> a) of the posterior.

    ξ itself is checked by test_xi_of_a_monotone_function.
    """
    path = make_case(
        tmp_path,
        "  a: {loi: normale, bande: {entre: [0, 1]}}\n"
        "  b: {loi: normale, bande: {entre: [0, 1]}}\n",
        Y_SCALAR,
        "np.savez(d + '/sorties.npz', y=p['a'] + p['b'])",
        members=30,
        iterations=1,
    )
    assert main(["run", str(path)]) == 0
    with np.load(iteration_parameters(path, 1)) as f:
        a, b = f["a"], f["b"]
    capfd.readouterr()

    assert main(["results", str(path)]) == 0

    out = capfd.readouterr().out
    # row a, column b
    assert re.search(rf"\(1\) a\b[^\n]* {xi(a, b):.2f}$", out, re.M)
    # row b, column a
    assert re.search(rf"\(2\) b\b[^\n]* {xi(b, a):.2f}\b", out, re.M)


def test_without_matplotlib_summaries_but_no_figure(
    tmp_path, capfd, monkeypatch
):
    """Without the optional matplotlib, check and results succeed."""
    path = make_case(tmp_path, PORO, Y_SCALAR, Y_EQUALS_PORO, iterations=1)
    monkeypatch.setitem(sys.modules, "matplotlib", None)

    assert main(["check", str(path)]) == 0
    assert main(["run", str(path)]) == 0
    assert main(["results", str(path)]) == 0

    assert list(tmp_path.rglob("*.png")) == []
    assert "matplotlib" in capfd.readouterr().out


def test_afficher_without_a_screen_saves_the_figure_and_opens_no_window(
    tmp_path, capfd
):
    """--afficher without a graphical screen (ssh without -X).

    A message, the figure saved, no window, never a wait.
    """
    plt = pytest.importorskip("matplotlib.pyplot")
    path = make_case(tmp_path, PORO, Y_SCALAR, Y_EQUALS_PORO)

    assert main(["check", str(path), "--afficher"]) == 0

    assert (path.parent / "esmda_check.png").is_file()
    assert plt.get_fignums() == []
    assert "--afficher" in capfd.readouterr().out


# ---------------- computations behind the figures and summaries -----------


@pytest.mark.parametrize(
    "y",
    [np.arange(20.0), -np.arange(20.0) ** 3],
    ids=["increasing", "decreasing"],
)
def test_xi_of_a_monotone_function(y):
    """Chatterjee (2021): without ties, y monotone in x gives 1 - 3/(n + 1)."""
    x = np.random.default_rng(0).permutation(20)

    assert xi(x.astype(float), y[x]) == pytest.approx(1 - 3 / 21, rel=1e-12)


def test_band_is_the_central_95_percent_and_the_median():
    """On 0, 1, …, 100, the 2.5 / 50 / 97.5 percentiles are 2.5 / 50 / 97.5."""
    np.testing.assert_allclose(
        _band(np.arange(101.0)), [2.5, 50.0, 97.5], rtol=1e-12
    )


def test_xi_of_a_constant_is_undefined():
    assert np.isnan(xi(np.arange(10.0), np.ones(10)))


@pytest.mark.parametrize(
    "v, log",
    [
        (np.array([0.2, 3.0, 10.0]), False),
        (np.array([1.0, 100.0]), True),
        (np.array([4.0, 4.0]), False),
        (np.array([0.0, 0.0]), False),
    ],
    ids=["linear", "log", "constant", "zero"],
)
def test_zoom_contains_the_posterior_with_a_nonzero_width(v, log):
    lo, hi = _zoom(v, log)

    assert lo < v.min() <= v.max() < hi


@pytest.mark.parametrize(
    "figure, screen",
    [
        ((1000, 500), (1920, 1080)),
        ((3000, 500), (1920, 1080)),
        ((500, 3000), (1920, 1080)),
    ],
    ids=["fits", "too wide", "too tall"],
)
def test_window_shrink_factor_fits_the_screen_and_never_enlarges(
    figure, screen
):
    f = _shrink_factor(figure, screen)

    assert f <= 1.0
    assert figure[0] * f <= screen[0] and figure[1] * f <= screen[1]


def test_window_shrink_factor_keeps_a_figure_that_already_fits():
    assert _shrink_factor((1000, 500), (1920, 1080)) == 1.0


@pytest.mark.parametrize(
    "distribution, scale",
    [("lognormale", "log"), ("normale", "linear"), ("uniforme", "linear")],
    ids=["lognormal", "normal", "uniform"],
)
def test_histogram_axis_scale_follows_the_distribution(distribution, scale):
    """A lognormal parameter is drawn in log: its histogram is in log scale."""
    plt = pytest.importorskip("matplotlib.pyplot")
    fig, ax = plt.subplots()

    values = np.array([1.0, 2.0, 5.0])
    _hist(ax, Parameter("x", distribution, 1.0, 10.0), [(values, {})])

    obtained = ax.get_xscale()
    plt.close(fig)
    assert obtained == scale
