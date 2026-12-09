"""Résumés et figures : `esmda check` (avant l'inversion) et `esmda results` (après).

Les figures demandent matplotlib (optionnel) : sans lui, seuls les résumés sont affichés.
"""
import numpy as np

from .prior import Z95
from .workflow import _rng, finished, iteration_dir


class ResultsError(ValueError):
    pass


LEGENDE_MAX = 10                                     # séries de mesures légendées sur la figure de check


NON_INTERACTIFS = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}   # moteurs sans fenêtre


def _pyplot(afficher=False):
    """pyplot, ou None sans matplotlib. Sans --afficher, moteur Agg (fichiers seulement)."""
    try:
        import matplotlib
    except ImportError:
        print("\n(matplotlib n'est pas installé : pas de figure. pip install matplotlib pour les avoir.)")
        return None
    if not afficher:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if afficher and plt.get_backend().lower() in NON_INTERACTIFS:
        print("\n(--afficher : pas d'écran graphique disponible (connexion sans « ssh -X » ?) ; "
              "les figures sont seulement enregistrées.)")
    return plt


def montrer():
    """Ouvre les figures gardées par --afficher, réduites pour tenir à l'écran ; rend la main à leur fermeture."""
    import matplotlib.pyplot as plt
    if not plt.get_fignums():
        return
    if plt.get_backend().lower() in NON_INTERACTIFS:     # message déjà donné par _pyplot
        plt.close("all")
        return
    ecran = _ecran()
    for n in plt.get_fignums():
        fig = plt.figure(n)
        if ecran:
            fig.set_size_inches(fig.get_size_inches() * _reduction(fig.get_size_inches() * fig.dpi, ecran))
    print("\nFigures ouvertes : fermez leurs fenêtres pour rendre la main.")
    plt.show()


def _ecran():
    """(largeur, hauteur) de l'écran en pixels, ou None si on ne sait pas le lire."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        taille = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return taille
    except Exception:                                 # pas de tkinter, ou pas d'écran
        return None


def _reduction(figure_px, ecran_px):
    """Facteur ≤ 1 pour que la figure tienne à l'écran (marge pour la barre de titre et d'outils)."""
    return min(1.0, 0.9 * ecran_px[0] / figure_px[0], 0.8 * ecran_px[1] / figure_px[1])


def _axes(plt, n, ncol=3):
    ncol = min(ncol, n)
    nrow = -(-n // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.2 * nrow), squeeze=False)
    for ax in axs.ravel():                       # 1e-4 → « 1.0 » et « 1e−4 » au bout de l'axe ; 10.5 inchangé
        ax.ticklabel_format(style="sci", scilimits=(-3, 3))
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    return fig, axs.ravel()


def _save(plt, fig, path, afficher=False):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    if not afficher:                                  # --afficher : gardée ouverte pour montrer()
        plt.close(fig)
    print(f"Figure : {path}")


def _band(A):
    return np.percentile(A, [2.5, 50, 97.5], axis=0)


def _hist(ax, p, series):
    """Histogrammes d'un scalaire, [(valeurs, réglages)…]. Loi lognormale : axe et classes en
    échelle log (l'échelle où esmda tire le paramètre)."""
    bins = 40
    if p.law == "lognormale":
        allv = np.concatenate([v for v, _ in series])
        bins = np.geomspace(allv.min(), allv.max(), 41)
        ax.set_xscale("log")
    for v, kw in series:
        ax.hist(v, bins=bins, **kw)


def _zoom(v, log=False):
    """Bornes d'axe sur l'étendue de v, 5 % de marge (en log pour une loi lognormale)."""
    lo, hi = (np.log(v.min()), np.log(v.max())) if log else (v.min(), v.max())
    m = 0.05 * (hi - lo) or 0.05 * abs(hi) or 1.0
    lo, hi = lo - m, hi + m
    return (np.exp(lo), np.exp(hi)) if log else (lo, hi)


CORR_MAX = 6                                        # au-delà : ni matrice de dépendance ni nuages de points


def xi(x, y):
    """ξ de Chatterjee (2021) : à quel point y est une fonction de x. ≈ 0 : indépendants ; 1 : y
    est exactement une fonction de x (quelle qu'elle soit). Non symétrique, calculé sur les rangs.
    Ex aequo en y traités par la formule générale ; ex aequo en x : ordre d'origine (reproductible)."""
    n = len(x)
    y = np.asarray(y)[np.argsort(x, kind="stable")]
    s = np.sort(y)
    r = np.searchsorted(s, y, side="right")         # r_i = #{j : y_j ≤ y_i}
    l = n - np.searchsorted(s, y, side="left")      # l_i = #{j : y_j ≥ y_i}
    den = 2 * np.sum(l * (n - l))
    return np.nan if den == 0 else 1 - n * np.abs(np.diff(r)).sum() / den    # y constant : non défini


def _stats(A):
    lo, _, hi = _band(A)
    return f"{A.mean():+.3g} ± {A.std(ddof=1):.3g} [{lo:.3g} ; {hi:.3g}]"


def _errorbar(ax, srs, **kw):
    ax.errorbar(srs.x, srs.values, yerr=2 * srs.sigma, fmt=".", ms=2, lw=0.4, **kw)


def _n(k, mot):
    """« 1 mesure », « 2 mesures »."""
    return f"{k} {mot}{'s' if k > 1 else ''}"


def _describe(p):
    if p.abscissa is None:
        out = f"scalaire, loi {p.law}, bande [{p.lo[0]:.4g} ; {p.hi[0]:.4g}]"
        if p.law == "normale":
            out += f", soit moyenne {(p.lo[0] + p.hi[0]) / 2:.4g}, écart-type {(p.hi[0] - p.lo[0]) / (2 * Z95):.4g}"
        return out
    return (f"courbe de {p.size} points, loi {p.law}, noyau {p.kernel}, longueur de corrélation "
            f"{p.corr_length:g}, bande de [{p.lo.min():.4g} ; {p.hi.max():.4g}]")


# ---------------- esmda check ----------------

def check(cfg, figure, afficher=False):
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["sorties"]
    w = max(24, *(len(n) + 1 for n in [*prior.slices, *obs.slices]))
    print("Paramètres (prior) :")
    for p in prior.params:
        print(f"  {p.name:<{w}s} {_describe(p)}")
    print(f"  Total : {_n(prior.size, 'valeur')} par membre (Nm)\n\nSorties mesurées :")
    for srs in obs.series:
        if srs.x is None:
            print(f"  {srs.name:<{w}s} {'scalaire':>12s}, valeur {srs.values[0]:.4g}, sigma = {srs.sigma[0]:g}")
            continue
        where = f"en {srs.x[0]:.4g}" if srs.x.size == 1 else f"abscisses de {srs.x[0]:.4g} à {srs.x[-1]:.4g}"
        lo, hi = srs.sigma.min(), srs.sigma.max()
        sig = f"sigma = {lo:g}" if lo == hi else f"sigma de {lo:.4g} à {hi:.4g} (fichier)"
        print(f"  {srs.name:<{w}s} {_n(srs.x.size, 'mesure'):>12s}, {where}, {sig}")
    print(f"  Total : {_n(obs.size, 'donnée')} (Nd)\n\nES-MDA :")
    print(f"  {s['membres']} membres, {s['iterations']} itérations (alpha = {s['iterations']}) "
          f"=> {s['membres'] * (s['iterations'] + 1)} calculs ({s['iterations'] + 1} ensembles, posterior compris)")
    print(f"  dossier de travail : {s['dossier']}")

    plt = _pyplot(afficher)
    if plt is None:
        return
    X = prior.to_physical(prior.sample_m(s["membres"], _rng(s["graine"], 0)))   # = itération 0 de esmda run
    courbes = [srs for srs in obs.series if srs.x is not None]
    scalaires = [srs for srs in obs.series if srs.x is None]
    fig, axs = _axes(plt, len(prior.params) + bool(courbes))   # mesures scalaires : dans le résumé texte
    for ax, p in zip(axs, prior.params):
        if p.abscissa is None:
            _hist(ax, p, [(X[p.name], {"color": "tab:blue", "alpha": 0.6})])
            ax.axvspan(p.lo[0], p.hi[0], color="tab:orange", alpha=0.2, label="bande demandée")
        else:
            ax.fill_between(p.abscissa, p.lo, p.hi, color="tab:orange", alpha=0.2, label="bande demandée")
            ax.plot(p.abscissa, np.percentile(X[p.name], [2.5, 97.5], axis=0).T, "k--", lw=0.8,
                    label=["bande obtenue (95 % des tirages)", None])
            ax.plot(p.abscissa, X[p.name][:8].T, lw=1)
        ax.set(title=f"{p.name}  ({p.law})", xlabel=p.abscissa_name or p.name)
        ax.legend(fontsize=8)
    if courbes:
        ax = axs[len(prior.params)]
        n = len(courbes)
        for srs in courbes:                      # au-delà de 10 séries, couleurs répétées : pas de légende
            _errorbar(ax, srs, label=f"{srs.name} (±2σ)" if n <= LEGENDE_MAX else None)
        titre = "Mesures" if n <= LEGENDE_MAX else f"Mesures ({n} séries)"
        if scalaires:                            # pas d'abscisse commune : seulement dans le résumé texte
            titre += f" (+ {_n(len(scalaires), 'mesure')} scalaire{'s' if len(scalaires) > 1 else ''})"
        ax.set_title(titre)
        if n <= LEGENDE_MAX:
            ax.legend(fontsize=8)
    _save(plt, fig, figure, afficher)


# ---------------- esmda results ----------------

def _npz(path):
    with np.load(path) as f:
        return dict(f)


def load(cfg, truth_path=None):
    """Prior (itération 0) et posterior (itération Na) d'une inversion finie."""
    root, na = cfg["esmda"]["dossier"], cfg["esmda"]["iterations"]
    if finished(cfg) <= na:
        raise ResultsError(f"L'inversion de « {root} » n'est pas finie (ou pas commencée) : lancez `esmda run`.")
    r = {}
    for tag, k in (("prior", 0), ("post", na)):
        folder = iteration_dir(root, k)
        r[tag] = {"parametres": _npz(folder / "parametres.npz"), "sorties": _npz(folder / "sorties.npz"),
                  "d": np.load(folder / "d.npy")}
    r["truth"] = None
    if truth_path is not None:
        try:
            r["truth"] = _npz(truth_path)
        except (OSError, ValueError) as e:
            raise ResultsError(f"Impossible de lire la vérité « {truth_path} » ({e}).") from None
        missing = [p.name for p in cfg["prior"].params if p.name not in r["truth"]]
        if missing:
            raise ResultsError(f"La vérité « {truth_path} » ne contient pas : {', '.join(missing)}.")
        for p in cfg["prior"].params:                # un scalaire peut être enregistré en (1,) : on aplatit
            t = np.ravel(np.asarray(r["truth"][p.name], dtype=float))
            if t.size != p.size:
                raise ResultsError(f"La vérité « {truth_path} », « {p.name} » : {t.size} valeur(s), {p.size} "
                                   f"attendue(s) ({'scalaire' if p.abscissa is None else 'une par point de la courbe'}).")
            r["truth"][p.name] = t[0] if p.abscissa is None else t
    return r


def results(cfg, r, afficher=False):
    prior, obs = cfg["prior"], cfg["sorties"]
    P, Q, T = r["prior"]["parametres"], r["post"]["parametres"], r["truth"]
    scal = [p.name for p in prior.params if p.abscissa is None]
    curves = [p.name for p in prior.params if p.abscissa is not None]
    if scal:
        print("Paramètres scalaires : prior -> posterior, moyenne ± écart-type [bande à 95 %]")
        w = max(len(n) for n in scal)
        w0 = max(len(_stats(P[n])) for n in scal)
        for n in scal:
            line = f"  {n:<{w}s}   {_stats(P[n]):>{w0}s}   ->   {_stats(Q[n])}"
            if T:
                lo, _, hi = _band(Q[n])
                line += f"   vérité {T[n]:.4g} ({'dans' if lo <= T[n] <= hi else 'HORS de'} la bande)"
            print(line)
        if len(scal) > CORR_MAX:
            print(f"  ({len(scal)} paramètres scalaires : au-delà de {CORR_MAX}, ni matrice de dépendance "
                  f"ni nuages de points.)")
        elif len(scal) > 1:
            print("\nDépendances du posterior : ξ de Chatterjee, ligne -> colonne (0 : indépendants ;"
                  "\n1 : la colonne est une fonction de la ligne)")
            print(" " * (w + 7) + "".join(f"{f'({j})':>7s}" for j in range(1, len(scal) + 1)))
            for i, a in enumerate(scal, 1):
                print(f"  {f'({i})':>3s} {a:<{w}s} " + "".join(f"{'—':>7s}" if a == b or np.isnan(v := xi(Q[a], Q[b])) else f"{v:7.2f}"
                                                         for b in scal))
    if curves:
        print(f"{chr(10) if scal else ''}Courbes ({', '.join(curves)}) : voir la figure resultats_parametres.png")
    print("\nSorties : écart moyen calcul / mesures, en sigma (≈ 1 : ajusté au bruit près)")
    e0, e1 = obs.misfit(r["prior"]["d"]), obs.misfit(r["post"]["d"])
    w = max(24, *(len(n) + 1 for n in e0))
    for name in e0:
        print(f"  {name:<{w}s} prior {e0[name]:8.2f}   ->   posterior {e1[name]:6.2f}")

    plt = _pyplot(afficher)
    if plt is None:
        return
    root = cfg["esmda"]["dossier"]
    panels = ([(p, z) for p in prior.params if p.abscissa is None for z in (False, True)]
              + [(p, False) for p in prior.params if p.abscissa is not None])
    fig, axs = _axes(plt, len(panels), 2 if scal else 3)   # une ligne par scalaire : complet | zoom
    for ax, (p, zoom) in zip(axs, panels):            # scalaire : prior + posterior, puis zoom sur le posterior
        if p.abscissa is None:
            post = {"color": "tab:blue", "alpha": 0.6, "label": "posterior"}
            _hist(ax, p, [(Q[p.name], post)] if zoom else [(P[p.name], {"color": "0.7", "label": "prior"}),
                                                          (Q[p.name], post)])
            if T:
                ax.axvline(T[p.name], color="k", ls="--", label="vérité")
            if zoom:
                ax.set_xlim(_zoom(Q[p.name], p.law == "lognormale"))
        else:
            lo0, _, hi0 = _band(P[p.name])
            lo1, med, hi1 = _band(Q[p.name])
            ax.fill_between(p.abscissa, lo0, hi0, color="0.8", label="prior (95 %)")
            ax.fill_between(p.abscissa, lo1, hi1, color="tab:blue", alpha=0.35, label="posterior (95 %)")
            ax.plot(p.abscissa, med, color="tab:blue", lw=1.5, label="posterior (médiane)")
            if T:
                ax.plot(p.abscissa, T[p.name], "k--", lw=1.5, label="vérité")
        ax.set(title=f"{p.name} : posterior (zoom)" if zoom else p.name, xlabel=p.abscissa_name or p.name)
        ax.legend(fontsize=8)
    _save(plt, fig, root / "resultats_parametres.png", afficher)

    if 1 < len(scal) <= CORR_MAX:                      # nuages de points 2 à 2
        pairs = [(i, j) for i in range(len(scal)) for j in range(i + 1, len(scal))]
        log = {p.name for p in prior.params if p.law == "lognormale"}
        fig, axs = _axes(plt, len(pairs))
        for ax, (i, j) in zip(axs, pairs):
            a, b = scal[i], scal[j]
            ax.scatter(P[a], P[b], s=4, color="0.7", label="prior")
            ax.scatter(Q[a], Q[b], s=4, color="tab:blue", alpha=0.6, label="posterior")
            if T:
                ax.plot(T[a], T[b], "kx", ms=10, mew=2, label="vérité")
            ax.set(xlabel=a, ylabel=b)                     # pas de titre : les noms sont sur les axes
            if a in log:
                ax.set_xscale("log")
            if b in log:
                ax.set_yscale("log")
            ax.set_xlim(_zoom(Q[a], a in log))             # zoom sur le posterior : sa dépendance se voit
            ax.set_ylim(_zoom(Q[b], b in log))
            ax.legend(fontsize=8)
        _save(plt, fig, root / "resultats_correlations.png", afficher)

    fig, axs = _axes(plt, len(obs.series))
    for ax, srs in zip(axs, obs.series):
        if srs.x is None or r["prior"]["sorties"][f"{srs.name}.abscisse"].size == 1:   # sortie scalaire
            val = lambda tag: np.ravel(r[tag]["sorties"][srs.name])            # noqa: E731  (Ne,) ou (Ne, 1)
            ax.hist(val("prior"), bins=40, color="0.7", label="prior calculé")
            ax.hist(val("post"), bins=40, color="tab:blue", alpha=0.6, label="posterior calculé")
            v, s = srs.values[0], srs.sigma[0]
            ax.axvspan(v - 2 * s, v + 2 * s, color="tab:red", alpha=0.15, label="mesure (±2σ)")
            ax.axvline(v, color="tab:red", lw=1)
            ax.set(title=srs.name, xlabel=srs.name)
            ax.legend(fontsize=8)
            continue
        for tag, label, style in (("prior", "prior", {"color": "0.8"}),
                                  ("post", "posterior", {"color": "tab:blue", "alpha": 0.35})):
            S = r[tag]["sorties"]
            lo, med, hi = _band(S[srs.name])
            ax.fill_between(S[f"{srs.name}.abscisse"], lo, hi, label=f"{label} calculé (95 %)", **style)
        ax.plot(S[f"{srs.name}.abscisse"], med, color="tab:blue", lw=1.2, label="posterior calculé (médiane)")
        _errorbar(ax, srs, color="tab:red", label="mesures (±2σ)")
        # cadré sur le posterior et les mesures : le prior, bien plus large, sert de fond
        y = np.r_[lo, hi, srs.values - 2 * srs.sigma, srs.values + 2 * srs.sigma]
        pad = 0.08 * np.ptp(y)
        ax.set(ylim=(y.min() - pad, y.max() + pad), title=srs.name)
        ax.legend(fontsize=8)
    _save(plt, fig, root / "resultats_sorties.png", afficher)
