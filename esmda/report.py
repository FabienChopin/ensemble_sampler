"""Résumés et figures : `esmda check` (avant l'inversion) et `esmda results` (après).

Les figures demandent matplotlib (optionnel) : sans lui, seuls les résumés sont affichés.
"""
import numpy as np

from .workflow import _rng, finished, iteration_dir


class ResultsError(ValueError):
    pass


def _pyplot():
    try:
        import matplotlib
    except ImportError:
        print("\n(matplotlib n'est pas installé : pas de figure. pip install matplotlib pour les avoir.)")
        return None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _axes(plt, n):
    ncol = min(3, n)
    nrow = -(-n // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.2 * nrow), squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    return fig, axs.ravel()


def _save(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Figure : {path}")


def _band(A):
    return np.percentile(A, [2.5, 50, 97.5], axis=0)


def _xlabel(c):
    return "temps (s)" if c.grid_name == "temps" else "température (K)"


def _errorbar(ax, srs, **kw):
    ax.errorbar(srs.times, srs.values, yerr=2 * srs.sigma, fmt=".", ms=2, lw=0.4, **kw)


# ---------------- esmda check ----------------

def check(cfg, figure):
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["donnees"]
    print("Paramètres (prior) :")
    for c in prior.curves:
        print(f"  {c.name:<24s} {c.size:6d} points, noyau {c.kernel}, longueur de corrélation "
              f"{c.corr_length:g}, bande à 95 % de [{c.lo.min():.4g} ; {c.hi.max():.4g}]")
    print(f"  Total : {prior.size} valeurs par membre (Nm)\n\nDonnées mesurées :")
    for srs in obs.series:
        print(f"  {srs.name:<24s} {srs.times.size:6d} mesures jusqu'à {srs.times[-1]:.4g} s, "
              f"sigma = {srs.sigma:g} K, position = {srs.position:g}")
    print(f"  Total : {obs.size} données (Nd)\n\nES-MDA :")
    print(f"  {s['membres']} membres, {s['iterations']} itérations (alpha = {s['iterations']}) "
          f"=> {s['membres'] * (s['iterations'] + 1)} simulations ({s['iterations'] + 1} ensembles, posterior compris)")
    print(f"  dossier de travail : {s['dossier']}")

    plt = _pyplot()
    if plt is None:
        return
    # mêmes tirages que l'itération 0 de `esmda run`
    X = prior.split(np.exp(prior.sample_m(s["membres"], _rng(s["graine"], 0))))
    fig, axs = _axes(plt, len(prior.curves) + 1)
    for ax, c in zip(axs, prior.curves):
        ax.fill_between(c.grid, c.lo, c.hi, color="tab:orange", alpha=0.2, label="bande demandée (95 %)")
        ax.plot(c.grid, np.percentile(X[c.name], [2.5, 97.5], axis=0).T, "k--", lw=0.8)
        ax.plot(c.grid, X[c.name][:8].T, lw=1)
        ax.set(title=f"{c.name}  ({c.kernel}, longueur {c.corr_length:g})", xlabel=_xlabel(c))
        ax.legend(fontsize=8)
    ax = axs[len(prior.curves)]
    for srs in obs.series:
        _errorbar(ax, srs, label=f"{srs.name} (±2σ)")
    ax.set(title="Données mesurées", xlabel="temps (s)", ylabel="température (K)")
    ax.legend(fontsize=8)
    _save(plt, fig, figure)


# ---------------- esmda results ----------------

def load(cfg, truth_path=None):
    """Prior (itération 0) et posterior (itération Na) d'une inversion finie."""
    root, na, nx = cfg["esmda"]["dossier"], cfg["esmda"]["iterations"], cfg["prior"].size
    if finished(cfg) <= na:
        raise ResultsError(f"L'inversion de « {root} » n'est pas finie (ou pas commencée) : lancez `esmda run`.")
    r = {}
    for tag, k in (("prior", 0), ("post", na)):
        for f in ("entree_code", "sorties_code", "d"):
            r[f"{f}_{tag}"] = np.load(iteration_dir(root, k) / f"{f}.npy")
    r["truth"] = None
    if truth_path is not None:
        try:
            r["truth"] = np.load(truth_path).astype(float).ravel()
        except (OSError, ValueError) as e:
            raise ResultsError(f"Impossible de lire la vérité « {truth_path} » ({e}).") from None
        if r["truth"].size != nx:
            raise ResultsError(f"La vérité « {truth_path} » contient {r['truth'].size} valeurs, {nx} attendues.")
    return r


def results(cfg, r):
    prior, obs, t = cfg["prior"], cfg["donnees"], cfg["grilles"]["temps"]
    P, Q = prior.split(r["entree_code_prior"]), prior.split(r["entree_code_post"])
    T = prior.split(r["truth"][None]) if r["truth"] is not None else None
    print("Paramètres : largeur de la bande à 95 %, posterior / prior (100 % = rien appris)"
          + ("\n             et part de la vérité dans la bande à 95 % du posterior" if T else ""))
    for c in prior.curves:
        lo0, _, hi0 = _band(P[c.name])
        lo1, _, hi1 = _band(Q[c.name])
        line = f"  {c.name:<24s} largeur {100 * np.mean((hi1 - lo1) / (hi0 - lo0)):5.1f} %"
        if T:
            inside = np.mean((T[c.name][0] >= lo1) & (T[c.name][0] <= hi1))
            line += f"   vérité dans la bande : {100 * inside:5.1f} % des points"
        print(line)
    print("\nSorties : écart moyen simulation / mesures, en sigma (≈ 1 : ajusté au bruit près)")
    e0, e1 = obs.misfit(r["d_prior"]), obs.misfit(r["d_post"])
    for name in e0:
        print(f"  {name:<24s} prior {e0[name]:8.2f}   ->   posterior {e1[name]:6.2f}")

    plt = _pyplot()
    if plt is None:
        return
    root = cfg["esmda"]["dossier"]
    fig, axs = _axes(plt, len(prior.curves))
    for ax, c in zip(axs, prior.curves):
        lo0, _, hi0 = _band(P[c.name])
        lo1, med, hi1 = _band(Q[c.name])
        ax.fill_between(c.grid, lo0, hi0, color="0.8", label="prior (95 %)")
        ax.fill_between(c.grid, lo1, hi1, color="tab:blue", alpha=0.35, label="posterior (95 %)")
        ax.plot(c.grid, med, color="tab:blue", lw=1.5, label="posterior (médiane)")
        if T:
            ax.plot(c.grid, T[c.name][0], "k--", lw=1.5, label="vérité")
        ax.set(title=c.name, xlabel=_xlabel(c))
        ax.legend(fontsize=8)
    _save(plt, fig, root / "resultats_parametres.png")

    fig, axs = _axes(plt, len(obs.series))
    for k, (ax, srs) in enumerate(zip(axs, obs.series)):
        lo0, _, hi0 = _band(r["sorties_code_prior"][:, k])
        lo1, med, hi1 = _band(r["sorties_code_post"][:, k])
        ax.fill_between(t, lo0, hi0, color="0.8", label="prior simulé (95 %)")
        ax.fill_between(t, lo1, hi1, color="tab:blue", alpha=0.35, label="posterior simulé (95 %)")
        ax.plot(t, med, color="tab:blue", lw=1.2, label="posterior simulé (médiane)")
        _errorbar(ax, srs, color="tab:red", label="mesures (±2σ)")
        # cadré sur le posterior et les mesures : le prior, bien plus large, sert de fond
        y = np.r_[lo1, hi1, srs.values - 2 * srs.sigma, srs.values + 2 * srs.sigma]
        pad = 0.08 * np.ptp(y)
        ax.set(ylim=(y.min() - pad, y.max() + pad), title=f"{srs.name}  (position {srs.position:g})",
               xlabel="temps (s)", ylabel="température (K)")
        ax.legend(fontsize=8)
    _save(plt, fig, root / "resultats_sorties.png")
