"""`esmda check` : résumé de la configuration et figure du prior, avant tout calcul."""
from pathlib import Path

import numpy as np

from .prior import Prior


def summary(cfg):
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["donnees"]
    lines = ["Paramètres (prior) :"]
    for c in prior.curves:
        lines.append(
            f"  {c.name:<24s} {c.size:6d} points, noyau {c.kernel}, "
            f"longueur de corrélation {c.corr_length:g}, bande à 95 % de "
            f"[{c.lo.min():.4g} ; {c.hi.max():.4g}]"
        )
    lines.append(f"  Total : {prior.size} valeurs par membre (Nx)")
    lines.append("\nDonnées mesurées :")
    lines.append(obs.summary())
    lines.append("\nES-MDA :")
    lines.append(f"  {s['membres']} membres, {s['iterations']} itérations (alpha = {s['iterations']} à chaque itération)")
    lines.append(
        f"  => {s['membres'] * (s['iterations'] + 1)} simulations au total "
        f"({s['iterations'] + 1} ensembles : {s['iterations']} itérations + simulation du posterior)"
    )
    lines.append(f"  dossier de travail : {s['dossier']}")
    lines.append(f"  commande de simulation : {s['simulation']}")
    return "\n".join(lines)


def plot(cfg, out_path, n_curves=8):
    """Trace le prior (bande demandée, 95 % des membres, n_curves premiers membres) et les données."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prior, obs = cfg["prior"], cfg["donnees"]
    from .workflow import _rng
    # mêmes tirages que l'itération 0 de `esmda run` : les courbes tracées sont les premiers membres
    U = prior.sample_u(cfg["esmda"]["membres"], _rng(cfg["esmda"]["graine"], 0))
    parts = prior.split(Prior.to_physical(U))

    panels = len(prior.curves) + 1
    ncol = min(3, panels)
    nrow = int(np.ceil(panels / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.2 * nrow), squeeze=False)
    axs = axs.ravel()
    for ax, c in zip(axs, prior.curves):
        X = parts[c.name]
        ax.fill_between(c.grid, c.lo, c.hi, color="tab:orange", alpha=0.2, label="bande demandée (95 %)")
        q = np.percentile(X, [2.5, 97.5], axis=0)
        ax.plot(c.grid, q.T, "k--", lw=0.8)
        ax.plot([], [], "k--", lw=0.8, label="95 % des tirages")
        ax.plot(c.grid, X[:n_curves].T, lw=1)
        ax.set_title(f"{c.name}  ({c.kernel}, longueur {c.corr_length:g})")
        ax.set_xlabel("temps (s)" if c.grid is cfg["grilles"]["temps"] or np.array_equal(c.grid, cfg["grilles"]["temps"]) else "température (K)")
        ax.legend(fontsize=8, loc="best")
    ax = axs[len(prior.curves)]
    for srs in obs.series:
        ax.errorbar(srs.times, srs.values, yerr=2 * srs.sigma, fmt=".", ms=2, lw=0.5,
                    label=f"{srs.name} (±2σ = {2 * srs.sigma:g} K)")
    ax.set_title("Données mesurées")
    ax.set_xlabel("temps (s)"); ax.set_ylabel("température (K)")
    ax.set_xlim(cfg["grilles"]["temps"][0], cfg["grilles"]["temps"][-1])
    ax.legend(fontsize=8)
    for ax in axs[panels:]:
        ax.axis("off")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
