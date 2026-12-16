"""Summaries and figures: `esmda check` (before) and `esmda results` (after).

Figures need matplotlib (optional): without it, only the summaries are
printed.
"""

import numpy as np

from .prior import Z95
from .workflow import _rng, finished, iteration_dir


class ResultsError(ValueError):
    """Error while reading the results of an inversion."""


# Measured series with a legend on the check figure.
MAX_LEGEND = 10

# Matplotlib backends without a window.
NON_INTERACTIVE = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}

# Above this number of scalar parameters: no dependence matrix and no
# scatter plots.
MAX_CORR = 6


def _pyplot(show=False):
    """Return pyplot, or None without matplotlib.

    Without --afficher, uses the Agg backend (files only).
    """
    try:
        import matplotlib
    except ImportError:
        print(
            "\n(matplotlib n'est pas installé : pas de figure. "
            "pip install matplotlib pour les avoir.)"
        )
        return None
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if show and plt.get_backend().lower() in NON_INTERACTIVE:
        print(
            "\n(--afficher : pas d'écran graphique disponible (connexion "
            "sans « ssh -X » ?) ; les figures sont seulement enregistrées.)"
        )
    return plt


def show():
    """Open the figures kept by --afficher, shrunk to fit the screen.

    Returns when their windows are closed.
    """
    import matplotlib.pyplot as plt

    if not plt.get_fignums():
        return
    if plt.get_backend().lower() in NON_INTERACTIVE:
        plt.close("all")  # message already given by _pyplot
        return
    screen = _screen_size()
    for n in plt.get_fignums():
        fig = plt.figure(n)
        if screen:
            size = fig.get_size_inches()
            fig.set_size_inches(size * _shrink_factor(size * fig.dpi, screen))
    print("\nFigures ouvertes : fermez leurs fenêtres pour rendre la main.")
    plt.show()


def _screen_size():
    """Return the (width, height) of the screen in pixels, or None."""
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:  # no tkinter, or no screen
        return None


def _shrink_factor(figure_px, screen_px):
    """Return a factor ≤ 1 so that the figure fits the screen.

    Leaves a margin for the title bar and the toolbar.
    """
    width = 0.9 * screen_px[0] / figure_px[0]
    height = 0.8 * screen_px[1] / figure_px[1]
    return min(1.0, width, height)


def _axes(plt, n, ncol=3):
    ncol = min(ncol, n)
    nrow = -(-n // ncol)
    fig, axs = plt.subplots(
        nrow, ncol, figsize=(6 * ncol, 4.2 * nrow), squeeze=False
    )
    for ax in axs.ravel():
        # 1e-4 → « 1.0 » and « 1e−4 » at the end of the axis; 10.5 unchanged
        ax.ticklabel_format(style="sci", scilimits=(-3, 3))
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    return fig, axs.ravel()


def _save(plt, fig, path, show=False):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    if not show:  # --afficher: kept open for show()
        plt.close(fig)
    print(f"Figure : {path}")


def _band(A):
    return np.percentile(A, [2.5, 50, 97.5], axis=0)


def _hist(ax, p, series):
    """Draw histograms of a scalar parameter.

    Lognormal distribution: axis and bins in log scale (the scale where
    esmda draws the parameter).

    Args:
        ax: The matplotlib axes.
        p: The Parameter.
        series: [(values, matplotlib settings)…].
    """
    bins = 40
    if p.distribution == "lognormale":
        allv = np.concatenate([v for v, _ in series])
        bins = np.geomspace(allv.min(), allv.max(), 41)
        ax.set_xscale("log")
    for v, kw in series:
        ax.hist(v, bins=bins, **kw)


def _zoom(v, log=False):
    """Return axis limits on the range of v, with a 5% margin.

    In log for a lognormal distribution.
    """
    lo, hi = (np.log(v.min()), np.log(v.max())) if log else (v.min(), v.max())
    m = 0.05 * (hi - lo) or 0.05 * abs(hi) or 1.0
    lo, hi = lo - m, hi + m
    return (np.exp(lo), np.exp(hi)) if log else (lo, hi)


def xi(x, y):
    """Return Chatterjee's ξ (2021): how much y is a function of x.

    ≈ 0: independent; 1: y is exactly a function of x (whatever it is).
    Not symmetric, computed on ranks. Ties in y are handled by the general
    formula; ties in x keep the original order (reproducible).

    Args:
        x: Values, (n,).
        y: Values, (n,).

    Returns:
        ξ, or NaN if y is constant (not defined).
    """
    n = len(x)
    y = np.asarray(y)[np.argsort(x, kind="stable")]
    s = np.sort(y)
    r = np.searchsorted(s, y, side="right")  # r_i = #{j : y_j ≤ y_i}
    # g_i = #{j : y_j ≥ y_i} (l_i in the article)
    g = n - np.searchsorted(s, y, side="left")
    den = 2 * np.sum(g * (n - g))
    return np.nan if den == 0 else 1 - n * np.abs(np.diff(r)).sum() / den


def _stats(A):
    lo, _, hi = _band(A)
    return f"{A.mean():+.3g} ± {A.std(ddof=1):.3g} [{lo:.3g} ; {hi:.3g}]"


def _errorbar(ax, srs, **kw):
    ax.errorbar(
        srs.x, srs.values, yerr=2 * srs.sigma, fmt=".", ms=2, lw=0.4, **kw
    )


def _count(k, word):
    """Return « 1 mesure », « 2 mesures »."""
    return f"{k} {word}{'s' if k > 1 else ''}"


def _describe(p):
    if p.abscissa is None:
        out = (
            f"scalaire, loi {p.distribution}, "
            f"bande [{p.lo[0]:.4g} ; {p.hi[0]:.4g}]"
        )
        if p.distribution == "normale":
            mean = (p.lo[0] + p.hi[0]) / 2
            sd = (p.hi[0] - p.lo[0]) / (2 * Z95)
            out += f", soit moyenne {mean:.4g}, écart-type {sd:.4g}"
        return out
    return (
        f"courbe de {p.size} points, loi {p.distribution}, noyau {p.kernel}, "
        f"longueur de corrélation {p.corr_length:g}, bande de "
        f"[{p.lo.min():.4g} ; {p.hi.max():.4g}]"
    )


def _describe_fixed(fixed, name):
    """Describe a fixed parameter in one line, for check."""
    v = np.asarray(fixed[name])
    if v.ndim == 0:
        return f"scalaire, valeur {float(v):.4g}"
    span = f"valeurs de {v.min():.4g} à {v.max():.4g}"
    x = fixed.get(f"{name}.abscisse")
    if x is None:
        return f"tableau de {v.size} valeurs sans abscisse, {span}"
    return (
        f"courbe de {v.size} points, abscisse de {x[0]:.4g} à {x[-1]:.4g}, "
        f"{span}"
    )


# ---------------- esmda check ----------------


def _print_check(cfg):
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["sorties"]
    names = [*prior.slices, *prior.fixed, *obs.slices]
    w = max(24, *(len(n) + 1 for n in names))
    print("Paramètres (prior) :")
    for p in prior.params:
        print(f"  {p.name:<{w}s} {_describe(p)}")
    print(f"  Total : {_count(prior.size, 'valeur')} par membre (Nm)\n")
    if prior.fixed:
        print("Paramètres fixés (même valeur pour tous les membres) :")
        for name in prior.fixed:
            if not name.endswith(".abscisse"):
                print(f"  {name:<{w}s} {_describe_fixed(prior.fixed, name)}")
        print()
    print("Sorties mesurées :")
    for srs in obs.series:
        if srs.x is None:
            print(
                f"  {srs.name:<{w}s} {'scalaire':>12s}, valeur "
                f"{srs.values[0]:.4g}, sigma = {srs.sigma[0]:g}"
            )
            continue
        if srs.x.size == 1:
            where = f"en {srs.x[0]:.4g}"
        else:
            where = f"abscisses de {srs.x[0]:.4g} à {srs.x[-1]:.4g}"
        lo, hi = srs.sigma.min(), srs.sigma.max()
        if lo == hi:
            sig = f"sigma = {lo:g}"
        else:
            sig = f"sigma de {lo:.4g} à {hi:.4g} (fichier)"
        count = _count(srs.x.size, "mesure")
        print(f"  {srs.name:<{w}s} {count:>12s}, {where}, {sig}")
    print(f"  Total : {_count(obs.size, 'donnée')} (Nd)\n\nES-MDA :")
    ne, na = s["membres"], s["iterations"]
    print(
        f"  {ne} membres, {na} itérations (alpha = {na}) => "
        f"{ne * (na + 1)} calculs ({na + 1} ensembles, posterior compris)"
    )
    print(f"  dossier de travail : {s['dossier']}")


def check(cfg, figure, show=False):
    """Print the summary of a configuration and plot the prior.

    Args:
        cfg: The configuration, from config.load_config.
        figure: Path of the figure.
        show: Keep the figure open for show() (--afficher).
    """
    _print_check(cfg)
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["sorties"]
    plt = _pyplot(show)
    if plt is None:
        return
    # Same draw as iteration 0 of esmda run.
    X = prior.to_physical(prior.sample_m(s["membres"], _rng(s["graine"], 0)))
    curves = [srs for srs in obs.series if srs.x is not None]
    scalars = [srs for srs in obs.series if srs.x is None]
    # Scalar measurements: in the text summary only.
    fig, axs = _axes(plt, len(prior.params) + bool(curves))
    for ax, p in zip(axs, prior.params):
        if p.abscissa is None:
            _hist(ax, p, [(X[p.name], {"color": "tab:blue", "alpha": 0.6})])
            ax.axvspan(
                p.lo[0],
                p.hi[0],
                color="tab:orange",
                alpha=0.2,
                label="bande demandée",
            )
        else:
            ax.fill_between(
                p.abscissa,
                p.lo,
                p.hi,
                color="tab:orange",
                alpha=0.2,
                label="bande demandée",
            )
            ax.plot(
                p.abscissa,
                np.percentile(X[p.name], [2.5, 97.5], axis=0).T,
                "k--",
                lw=0.8,
                label=["bande obtenue (95 % des tirages)", None],
            )
            ax.plot(p.abscissa, X[p.name][:8].T, lw=1)
        ax.set(
            title=f"{p.name}  ({p.distribution})",
            xlabel=p.abscissa_name or p.name,
        )
        ax.legend(fontsize=8)
    if curves:
        ax = axs[len(prior.params)]
        n = len(curves)
        # Beyond MAX_LEGEND series, colours repeat: no legend.
        legend = n <= MAX_LEGEND
        for srs in curves:
            _errorbar(ax, srs, label=f"{srs.name} (±2σ)" if legend else None)
        title = "Mesures" if legend else f"Mesures ({n} séries)"
        if scalars:  # no common abscissa: in the text summary only
            plural = "s" if len(scalars) > 1 else ""
            title += (
                f" (+ {_count(len(scalars), 'mesure')} scalaire{plural})"
            )
        ax.set_title(title)
        if legend:
            ax.legend(fontsize=8)
    _save(plt, fig, figure, show)


# ---------------- esmda results ----------------


def _npz(path):
    with np.load(path) as f:
        return dict(f)


def _load_truth(cfg, truth_path):
    try:
        truth = _npz(truth_path)
    except (OSError, ValueError) as e:
        raise ResultsError(
            f"Impossible de lire la vérité « {truth_path} » ({e})."
        ) from None
    params = cfg["prior"].params
    missing = [p.name for p in params if p.name not in truth]
    if missing:
        raise ResultsError(
            f"La vérité « {truth_path} » ne contient pas : "
            f"{', '.join(missing)}."
        )
    for p in params:  # a scalar may be saved as (1,): flatten
        t = np.ravel(np.asarray(truth[p.name], dtype=float))
        if t.size != p.size:
            kind = (
                "scalaire"
                if p.abscissa is None
                else "une par point de la courbe"
            )
            raise ResultsError(
                f"La vérité « {truth_path} », « {p.name} » : {t.size} "
                f"valeur(s), {p.size} attendue(s) ({kind})."
            )
        truth[p.name] = t[0] if p.abscissa is None else t
    return truth


def load(cfg, truth_path=None):
    """Read the prior (iteration 0) and posterior (iteration Na).

    Args:
        cfg: The configuration, from config.load_config.
        truth_path: .npz of the true parameter values, or None.

    Returns:
        {"prior": …, "post": …, "truth": {name: value} or None}, where
        prior and post are {"parametres": …, "sorties": …, "d": …}.
    """
    root, na = cfg["esmda"]["dossier"], cfg["esmda"]["iterations"]
    if finished(cfg) <= na:
        raise ResultsError(
            f"L'inversion de « {root} » n'est pas finie (ou pas commencée) : "
            f"lancez `esmda run`."
        )
    r = {}
    for tag, k in (("prior", 0), ("post", na)):
        folder = iteration_dir(root, k)
        r[tag] = {
            "parametres": _npz(folder / "parametres.npz"),
            "sorties": _npz(folder / "sorties.npz"),
            "d": np.load(folder / "d.npy"),
        }
    r["truth"] = None
    if truth_path is not None:
        r["truth"] = _load_truth(cfg, truth_path)
    return r


def _print_dependence(scal, Q, w):
    print(
        "\nDépendances du posterior : ξ de Chatterjee, ligne -> colonne "
        "(0 : indépendants ;\n1 : la colonne est une fonction de la ligne)"
    )
    print(
        " " * (w + 7)
        + "".join(f"{f'({j})':>7s}" for j in range(1, len(scal) + 1))
    )
    for i, a in enumerate(scal, 1):
        cells = []
        for b in scal:
            v = np.nan if a == b else xi(Q[a], Q[b])
            cells.append(f"{'—':>7s}" if np.isnan(v) else f"{v:7.2f}")
        print(f"  {f'({i})':>3s} {a:<{w}s} " + "".join(cells))


def _print_results(cfg, r, scal, curves):
    obs = cfg["sorties"]
    P, Q, T = r["prior"]["parametres"], r["post"]["parametres"], r["truth"]
    if scal:
        print(
            "Paramètres scalaires : prior -> posterior, moyenne ± écart-type "
            "[bande à 95 %]"
        )
        w = max(len(n) for n in scal)
        w0 = max(len(_stats(P[n])) for n in scal)
        for n in scal:
            line = f"  {n:<{w}s}   {_stats(P[n]):>{w0}s}   ->   {_stats(Q[n])}"
            if T:
                lo, _, hi = _band(Q[n])
                inside = "dans" if lo <= T[n] <= hi else "HORS de"
                line += f"   vérité {T[n]:.4g} ({inside} la bande)"
            print(line)
        if len(scal) > MAX_CORR:
            print(
                f"  ({len(scal)} paramètres scalaires : au-delà de "
                f"{MAX_CORR}, ni matrice de dépendance ni nuages de points.)"
            )
        elif len(scal) > 1:
            _print_dependence(scal, Q, w)
    if curves:
        print(
            f"{chr(10) if scal else ''}Courbes ({', '.join(curves)}) : voir "
            f"la figure resultats_parametres.png"
        )
    print(
        "\nSorties : écart moyen calcul / mesures, en sigma (≈ 1 : ajusté au "
        "bruit près)"
    )
    e0, e1 = obs.misfit(r["prior"]["d"]), obs.misfit(r["post"]["d"])
    w = max(24, *(len(n) + 1 for n in e0))
    for name in e0:
        print(
            f"  {name:<{w}s} prior {e0[name]:8.2f}   ->   posterior "
            f"{e1[name]:6.2f}"
        )


def _plot_parameters(plt, cfg, r, scal, show):
    prior = cfg["prior"]
    P, Q, T = r["prior"]["parametres"], r["post"]["parametres"], r["truth"]
    # One row per scalar: full | zoom on the posterior. Then the curves.
    panels = [
        (p, z)
        for p in prior.params
        if p.abscissa is None
        for z in (False, True)
    ] + [(p, False) for p in prior.params if p.abscissa is not None]
    fig, axs = _axes(plt, len(panels), 2 if scal else 3)
    for ax, (p, zoom) in zip(axs, panels):
        if p.abscissa is None:
            post = {"color": "tab:blue", "alpha": 0.6, "label": "posterior"}
            if zoom:
                series = [(Q[p.name], post)]
            else:
                series = [
                    (P[p.name], {"color": "0.7", "label": "prior"}),
                    (Q[p.name], post),
                ]
            _hist(ax, p, series)
            if T:
                ax.axvline(T[p.name], color="k", ls="--", label="vérité")
            if zoom:
                ax.set_xlim(_zoom(Q[p.name], p.distribution == "lognormale"))
        else:
            lo0, _, hi0 = _band(P[p.name])
            lo1, med, hi1 = _band(Q[p.name])
            ax.fill_between(
                p.abscissa, lo0, hi0, color="0.8", label="prior (95 %)"
            )
            ax.fill_between(
                p.abscissa,
                lo1,
                hi1,
                color="tab:blue",
                alpha=0.35,
                label="posterior (95 %)",
            )
            ax.plot(
                p.abscissa,
                med,
                color="tab:blue",
                lw=1.5,
                label="posterior (médiane)",
            )
            if T:
                ax.plot(p.abscissa, T[p.name], "k--", lw=1.5, label="vérité")
        ax.set(
            title=f"{p.name} : posterior (zoom)" if zoom else p.name,
            xlabel=p.abscissa_name or p.name,
        )
        ax.legend(fontsize=8)
    _save(plt, fig, cfg["esmda"]["dossier"] / "resultats_parametres.png", show)


def _plot_pairs(plt, cfg, r, scal, show):
    """Scatter plots of the scalar parameters, two by two."""
    P, Q, T = r["prior"]["parametres"], r["post"]["parametres"], r["truth"]
    pairs = [
        (i, j) for i in range(len(scal)) for j in range(i + 1, len(scal))
    ]
    log = {
        p.name
        for p in cfg["prior"].params
        if p.distribution == "lognormale"
    }
    fig, axs = _axes(plt, len(pairs))
    for ax, (i, j) in zip(axs, pairs):
        a, b = scal[i], scal[j]
        ax.scatter(P[a], P[b], s=4, color="0.7", label="prior")
        ax.scatter(
            Q[a], Q[b], s=4, color="tab:blue", alpha=0.6, label="posterior"
        )
        if T:
            ax.plot(T[a], T[b], "kx", ms=10, mew=2, label="vérité")
        ax.set(xlabel=a, ylabel=b)  # no title: the names are on the axes
        if a in log:
            ax.set_xscale("log")
        if b in log:
            ax.set_yscale("log")
        # Zoom on the posterior, so that its dependence is visible.
        ax.set_xlim(_zoom(Q[a], a in log))
        ax.set_ylim(_zoom(Q[b], b in log))
        ax.legend(fontsize=8)
    path = cfg["esmda"]["dossier"] / "resultats_correlations.png"
    _save(plt, fig, path, show)


def _plot_scalar_output(ax, r, srs):
    def values(tag):  # (Ne,) or (Ne, 1)
        return np.ravel(r[tag]["sorties"][srs.name])

    ax.hist(values("prior"), bins=40, color="0.7", label="prior calculé")
    ax.hist(
        values("post"),
        bins=40,
        color="tab:blue",
        alpha=0.6,
        label="posterior calculé",
    )
    v, s = srs.values[0], srs.sigma[0]
    ax.axvspan(
        v - 2 * s, v + 2 * s, color="tab:red", alpha=0.15, label="mesure (±2σ)"
    )
    ax.axvline(v, color="tab:red", lw=1)
    ax.set(title=srs.name, xlabel=srs.name)
    ax.legend(fontsize=8)


def _plot_outputs(plt, cfg, r, show):
    obs = cfg["sorties"]
    fig, axs = _axes(plt, len(obs.series))
    for ax, srs in zip(axs, obs.series):
        abscissa = f"{srs.name}.abscisse"
        if srs.x is None or r["prior"]["sorties"][abscissa].size == 1:
            _plot_scalar_output(ax, r, srs)
            continue
        styles = (
            ("prior", "prior", {"color": "0.8"}),
            ("post", "posterior", {"color": "tab:blue", "alpha": 0.35}),
        )
        for tag, label, style in styles:
            S = r[tag]["sorties"]
            lo, med, hi = _band(S[srs.name])
            ax.fill_between(
                S[abscissa], lo, hi, label=f"{label} calculé (95 %)", **style
            )
        ax.plot(
            S[abscissa],
            med,
            color="tab:blue",
            lw=1.2,
            label="posterior calculé (médiane)",
        )
        _errorbar(ax, srs, color="tab:red", label="mesures (±2σ)")
        # Axes fitted to the posterior and the measurements: the much
        # wider prior is only a background.
        y = np.r_[
            lo, hi, srs.values - 2 * srs.sigma, srs.values + 2 * srs.sigma
        ]
        pad = 0.08 * np.ptp(y)
        ax.set(ylim=(y.min() - pad, y.max() + pad), title=srs.name)
        ax.legend(fontsize=8)
    _save(plt, fig, cfg["esmda"]["dossier"] / "resultats_sorties.png", show)


def results(cfg, r, show=False):
    """Print the prior -> posterior summary and plot the results.

    Args:
        cfg: The configuration, from config.load_config.
        r: The results, from load.
        show: Keep the figures open for show() (--afficher).
    """
    prior = cfg["prior"]
    scal = [p.name for p in prior.params if p.abscissa is None]
    curves = [p.name for p in prior.params if p.abscissa is not None]
    _print_results(cfg, r, scal, curves)
    plt = _pyplot(show)
    if plt is None:
        return
    _plot_parameters(plt, cfg, r, scal, show)
    if 1 < len(scal) <= MAX_CORR:
        _plot_pairs(plt, cfg, r, scal, show)
    _plot_outputs(plt, cfg, r, show)
