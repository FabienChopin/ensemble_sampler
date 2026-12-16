"""Demonstration: what several ES-MDA iterations bring, and what they cannot.

    python docs/demo_iterations.py      (~15 s; needs matplotlib)

Everything happens on ONE parameter m (prior: standard Gaussian), a model
d = g(m) and ONE measurement: the EXACT posterior is computed on a grid
(Bayes rule), so ES-MDA can be judged. Figures written to docs/figures/:

  iterations_scalaire.png   d = m + 0.3 m³ (curved, but monotone): one
                            iteration (Na = 1), then the 4 steps of Na = 4,
                            each in its column.
  iterations_bilan.png      same case: what is obtained on m, and by Na
                            (1 to 16).
  iterations_impossible.png d = m²: two values of m explain the measurement
                            (+1.5 and −1.5). ES-MDA does not move, whatever
                            Na.
  iterations_exemple.png    the esmda example (heated wall), 1 iteration
                            then 4: misfit to the measurements. No exact
                            posterior here, only the measurements.

A single iteration (Na = 1) is the "ensemble smoother" (ES): ES-MDA in one
go. All the figures use the esmda update (esmda.core.esmda_update) as is.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exemple"))
from simulateur_jouet import simulate  # noqa: E402

from esmda.config import load_config  # noqa: E402
from esmda.core import esmda_update  # noqa: E402

OUTPUT = ROOT / "docs" / "figures"
# grey, orange, blue, black
PRIOR, ONE, SEVERAL, EXACT = "0.6", "#f47230", "#257de0", "k"
NA = 4  # "several": like the example
NE, SEED = 2000, 1

CURVED = {
    "g": lambda m: m + 0.3 * m**3,
    "name": "d = m + 0,3 m³",
    "d_obs": 1.5 + 0.3 * 1.5**3,
    "sigma": 0.5,
    "truth": [1.5],
    "ylim": (-6, 9),
}
IMPOSSIBLE = {
    "g": lambda m: m**2,
    "name": "d = m²",
    "d_obs": 2.25,
    "sigma": 0.3,
    "truth": [-1.5, 1.5],
    "ylim": (-1, 9),
}
M = np.linspace(-3, 3, 601)  # m axis of the figures


def scalar_esmda(case, na, seed=SEED):
    """Return the successive ensembles, from the prior to the posterior.

    na + 1 arrays of NE values.
    """
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((NE, 1))
    ensembles = [m[:, 0]]
    for _ in range(na):
        m = esmda_update(
            m,
            case["g"](m),
            np.array([case["d_obs"]]),
            np.array([case["sigma"] ** 2]),
            na,
            rng,
        )
        ensembles.append(m[:, 0])
    return ensembles


def exact_posterior(case):
    """Return the exact density on M, its mean and its std.

    Prior N(0, 1) × likelihood of the measurement.
    """
    grid = np.linspace(-5, 5, 10001)
    p = np.exp(
        -(grid**2) / 2
        - (case["g"](grid) - case["d_obs"]) ** 2 / (2 * case["sigma"] ** 2)
    )
    p /= np.trapezoid(p, grid)
    mean = np.trapezoid(grid * p, grid)
    std = np.sqrt(np.trapezoid((grid - mean) ** 2 * p, grid))
    return np.interp(M, grid, p), mean, std


def plot_step(ax, ax_t, ax_m, case, before, after, color, title, exact):
    """Plot one ES-MDA step, in three bands from top to bottom, on the same m.

    - the (m, d) plane: the members BEFORE the step, on the curve, and the
      line ES-MDA fits on them (it is all it "sees" of the model);
    - the path of a few members: position before (top), after (bottom);
    - the distribution of m before (grey outline), after (colour), and the
      exact posterior (black).
    """
    g, d_obs, sigma = case["g"], case["d_obs"], case["sigma"]
    ax.axhspan(d_obs - 2 * sigma, d_obs + 2 * sigma, color="0.9", zorder=0)
    ax.plot(M, g(M), color="0.3", lw=1.5, zorder=1)
    shown = np.random.default_rng(0).choice(NE, 150, replace=False)
    ax.scatter(before[shown], g(before[shown]), s=8, color=PRIOR, zorder=2)
    slope = np.cov(before, g(before))[0, 1] / before.var(ddof=1)
    ax.plot(
        M,
        g(before).mean() + slope * (M - before.mean()),
        color=color,
        lw=1.5,
        ls="--",
        zorder=3,
    )
    ax.set(xlim=(M[0], M[-1]), ylim=case["ylim"], title=title)

    path = shown[:40]
    for i in path:
        ax_t.plot(
            [before[i], after[i]], [1, 0], color=color, lw=0.8, alpha=0.7
        )
    ax_t.scatter(
        before[path], np.ones(path.size), s=10, color=PRIOR, zorder=3
    )
    ax_t.scatter(after[path], np.zeros(path.size), s=10, color=color, zorder=3)
    ax_t.set(ylim=(-0.3, 1.3), yticks=[1, 0], yticklabels=["avant", "après"])

    bins = np.linspace(M[0], M[-1], 49)
    ax_m.hist(after, bins=bins, density=True, color=color, alpha=0.6)
    ax_m.hist(
        before, bins=bins, density=True, histtype="step", color=PRIOR, lw=1.2
    )
    ax_m.plot(M, exact, color=EXACT, lw=1.2)
    ax_m.set(xlim=(M[0], M[-1]), xlabel="paramètre m", yticks=[])


def add_legend(fig, step_color):
    """Add the shared legend, below the figure."""
    handles = [
        plt.Line2D([], [], color="0.3", lw=1.5),
        plt.Rectangle((0, 0), 1, 1, color="0.9"),
        plt.Line2D([], [], color=PRIOR, marker="o", ls="", ms=4),
        plt.Line2D([], [], color=step_color, lw=1.5, ls="--"),
        plt.Line2D([], [], color=step_color, lw=1),
        plt.Rectangle((0, 0), 1, 1, fill=False, ec=PRIOR, lw=1.2),
        plt.Rectangle((0, 0), 1, 1, color=step_color, alpha=0.6),
        plt.Line2D([], [], color=EXACT, lw=1.2),
    ]
    labels = [
        "vrai modèle",
        "mesure ± 2σ",
        "membres avant le pas",
        "droite ajustée sur eux par ES-MDA",
        "trajet de 40 membres (avant → après)",
        "m avant le pas",
        "m après le pas",
        "posterior exact",
    ]
    fig.legend(
        handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False
    )


def plot_columns(
    case, ensembles, colors, titles, title, filename, legend_color
):
    """Write a figure with one column per step."""
    n = len(titles)
    fig, axes = plt.subplots(
        3,
        n,
        figsize=(3.6 * n, 7.6),
        sharex="col",
        gridspec_kw={
            "height_ratios": [3, 0.8, 1.1],
            "hspace": 0.1,
            "wspace": 0.12,
        },
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.17)
    fig.suptitle(title, fontsize=13)
    exact = exact_posterior(case)[0]
    columns = zip(ensembles, colors, titles)
    for j, ((before, after), c, t) in enumerate(columns):
        plot_step(*axes[:, j], case, before, after, c, t, exact)
        if j:
            for ax in axes[:2, j]:
                ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("sortie du code d")
    axes[2, 0].set_ylabel("répartition\nde m")
    for ax in axes[0]:
        ax.text(
            0.03,
            0.97,
            case["name"],
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            color="0.3",
        )
    add_legend(fig, legend_color)
    fig.savefig(OUTPUT / filename, dpi=100)
    plt.close(fig)


def plot_scalar():
    """Write iterations_scalaire.png."""
    one, several = scalar_esmda(CURVED, 1), scalar_esmda(CURVED, NA)
    plot_columns(
        CURVED,
        [(one[0], one[1])] + [(several[k], several[k + 1]) for k in range(NA)],
        [ONE] + [SEVERAL] * NA,
        ["Na = 1 : le seul pas"]
        + [f"Na = {NA} : pas {k + 1} sur {NA}" for k in range(NA)],
        f"Un modèle courbe : une itération (orange), ou {NA} petits pas "
        f"(bleu)",
        "iterations_scalaire.png",
        SEVERAL,
    )


def plot_summary():
    """Write iterations_bilan.png.

    Returns:
        ({Na: (mean, std)}, (exact mean, exact std)).
    """
    exact, mean, std = exact_posterior(CURVED)
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.4), layout="constrained"
    )
    fig.suptitle(
        f"Un modèle courbe ({CURVED['name']}) : ce qu'on obtient sur m",
        fontsize=13,
    )
    bins = np.linspace(-3, 3, 61)
    ax.hist(
        scalar_esmda(CURVED, 0)[0],
        bins=bins,
        density=True,
        color="0.85",
        label="prior",
    )
    ax.hist(
        scalar_esmda(CURVED, 1)[-1],
        bins=bins,
        density=True,
        histtype="step",
        lw=2,
        color=ONE,
        label="1 itération",
    )
    ax.hist(
        scalar_esmda(CURVED, NA)[-1],
        bins=bins,
        density=True,
        histtype="step",
        lw=2,
        color=SEVERAL,
        label=f"{NA} itérations",
    )
    ax.plot(M, exact, color=EXACT, lw=1.5, label="posterior exact")
    ax.set(
        xlim=(-3, 3),
        xlabel="paramètre m",
        ylabel="densité",
        title=f"(a) Répartition de m ({NE} membres)",
    )
    ax.legend(loc="upper left", fontsize=8)

    nas = [1, 2, 4, 8, 16]
    stats = [
        (e[-1].mean(), e[-1].std())
        for e in (scalar_esmda(CURVED, na) for na in nas)
    ]
    ax2.axhspan(mean - std, mean + std, color="0.9")
    ax2.axhline(mean, color=EXACT, lw=1.2)
    ax2.text(
        len(nas) - 0.45,
        mean + std + 0.02,
        f"posterior exact : {mean:.2f} ± {std:.2f}",
        fontsize=8,
        ha="right",
        va="bottom",
    )
    for x, (mu, s) in enumerate(stats):
        ax2.errorbar(
            x,
            mu,
            yerr=s,
            fmt="o",
            ms=8,
            color=ONE if x == 0 else SEVERAL,
            capsize=4,
            lw=1.5,
        )
        ax2.text(
            x,
            mu - s - 0.03,
            f"{mu:.2f}\n± {s:.2f}",
            fontsize=8,
            ha="center",
            va="top",
        )
    ax2.set_xticks(range(len(nas)), [str(n) for n in nas])
    ax2.set(
        xlim=(-0.5, len(nas) - 0.4),
        ylim=(0.45, 1.75),
        xlabel="nombre d'itérations Na",
        ylabel="m : moyenne ± écart-type",
        title="(b) Selon le nombre d'itérations",
    )
    fig.savefig(OUTPUT / "iterations_bilan.png", dpi=100)
    plt.close(fig)
    return dict(zip(nas, stats)), (mean, std)


def plot_impossible():
    """Write iterations_impossible.png.

    Returns:
        (mean of m, std of m, misfit to the measurement in sigma).
    """
    e = scalar_esmda(IMPOSSIBLE, NA)
    plot_columns(
        IMPOSSIBLE,
        [(e[k], e[k + 1]) for k in range(NA)],
        [SEVERAL] * NA,
        [f"pas {k + 1} sur {NA} : rien ne bouge" for k in range(NA)],
        "Un cas hors de portée : m = +1,5 et m = −1,5 expliquent la mesure "
        "aussi bien\nLa droite ajustée est plate : ES-MDA ne voit aucun lien "
        "entre m et d, et ne bouge pas",
        "iterations_impossible.png",
        SEVERAL,
    )
    misfit = (
        np.sqrt(np.mean((IMPOSSIBLE["g"](e[-1]) - IMPOSSIBLE["d_obs"]) ** 2))
        / IMPOSSIBLE["sigma"]
    )
    return e[-1].mean(), e[-1].std(), misfit


def example_esmda(cfg, na):
    """Run the esmda example in memory; return the posterior d.

    Same draw and same updates as `esmda run`.
    """
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["sorties"]
    ne = s["membres"]
    m = prior.sample_m(ne, np.random.default_rng([s["graine"], 0]))
    for k in range(na + 1):
        d = obs.d_from_sorties(simulate(prior.to_physical(m), ne), ne)
        if k < na:
            m = esmda_update(
                m,
                d,
                obs.d_obs,
                obs.C_D,
                na,
                np.random.default_rng([s["graine"], k + 1]),
            )
    return d


def plot_example():
    """Write iterations_exemple.png.

    Returns:
        {Na: {series: misfit}}.
    """
    cfg = load_config(ROOT / "exemple" / "config.yaml")
    obs = cfg["sorties"]
    d = {1: example_esmda(cfg, 1), NA: example_esmda(cfg, NA)}
    misfits = {na: obs.misfit(dn) for na, dn in d.items()}
    fig, (a1, a2) = plt.subplots(
        1,
        2,
        figsize=(12, 4.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.4]},
    )
    fig.suptitle(
        "L'exemple d'esmda (mur chauffé) : 1 itération ou 4", fontsize=13
    )

    names = [s.name for s in obs.series]
    x = np.arange(len(names))
    for shift, na, c in ((-0.2, 1, ONE), (0.2, NA, SEVERAL)):
        v = [misfits[na][n] for n in names]
        plural = "s" if na > 1 else ""
        a1.bar(
            x + shift, v, width=0.38, color=c, label=f"{na} itération{plural}"
        )
        for xi, vi in zip(x + shift, v):
            a1.text(xi, vi + 0.04, f"{vi:.1f}", ha="center", fontsize=8)
    a1.axhline(
        1.0,
        color=EXACT,
        lw=0.8,
        ls="--",
        label="1 : ajusté au bruit de mesure près",
    )
    a1.set_xticks(
        x,
        [n.replace("_", "\n", 1).replace("_", " ") for n in names],
        fontsize=8,
    )
    a1.set(
        ylabel="écart moyen aux mesures (en σ)",
        title="(a) Écart des calculs du posterior aux mesures",
    )
    a1.legend(fontsize=8, loc="upper left")

    # The worst fitted in 1 iteration.
    series = max(names, key=lambda n: misfits[1][n])
    s = next(s for s in obs.series if s.name == series)
    sl = obs.slices[series]
    for na, c in ((1, ONE), (NA, SEVERAL)):
        lo, hi = np.percentile(d[na][:, sl], [2.5, 97.5], axis=0)
        plural = "s" if na > 1 else ""
        a2.fill_between(
            s.x,
            lo - s.values,
            hi - s.values,
            color=c,
            alpha=0.35,
            label=f"posterior, {na} itération{plural} (95 % des membres)",
        )
    a2.errorbar(
        s.x[::10],
        np.zeros_like(s.x[::10]),
        yerr=2 * s.sigma[::10],
        fmt="none",
        color=EXACT,
        lw=0.8,
        capsize=2,
        label="mesures ± 2σ (une sur 10)",
    )
    a2.axhline(0, color=EXACT, lw=0.8)
    a2.set(
        xlabel="temps (s)",
        ylabel="calcul − mesure (K)",
        title=f"(b) {series.replace('_', ' ')} : calculs du posterior, moins "
        f"la mesure",
    )
    a2.legend(fontsize=8, loc="best")
    fig.savefig(OUTPUT / "iterations_exemple.png", dpi=100)
    return misfits


if __name__ == "__main__":
    plot_scalar()
    stats, exact = plot_summary()
    print(
        f"Modèle courbe : exact {exact[0]:.2f} ± {exact[1]:.2f} ; "
        + " ; ".join(
            f"Na = {na} : {mu:.2f} ± {s:.2f}" for na, (mu, s) in stats.items()
        )
    )
    mu, s, misfit = plot_impossible()
    print(
        f"Cas impossible (d = m²), Na = {NA} : m = {mu:.2f} ± {s:.2f}, écart "
        f"à la mesure {misfit:.1f} σ (exact : deux bosses en ±1,5)"
    )
    for na, e in plot_example().items():
        print(
            f"Exemple, Na = {na} : "
            + ", ".join(f"{n} {v:.2f} σ" for n, v in e.items())
        )
    print(f"Figures dans {OUTPUT}")
