"""`esmda results` : ce qu'a donné une inversion terminée.

Compare le prior (iteration_0) et le posterior (iteration_Na) :
  - paramètres : bandes à 95 % et médianes, et la vérité si on la connaît (cas synthétique) ;
  - sorties du code de calcul : bandes à 95 % des simulations, et les mesures.
"""
from pathlib import Path

import numpy as np

from .workflow import STATE_FILE, _read_state, iteration_dir


class ResultsError(ValueError):
    pass


def load(cfg, truth_path=None):
    """Lit les fichiers d'une inversion terminée. Renvoie un dict de tableaux."""
    s, prior = cfg["esmda"], cfg["prior"]
    root, na = s["dossier"], s["iterations"]
    if not (root / STATE_FILE).exists():
        raise ResultsError(
            f"Aucune inversion dans « {root} ». Lancez d'abord `esmda run` avec cette configuration."
        )
    state = _read_state(root)
    if not state.get("posterior_simule", False):
        raise ResultsError(
            f"L'inversion de « {root} » n'est pas terminée "
            f"({state['iterations_terminees']}/{na} itérations, posterior non simulé). "
            f"Relancez `esmda run` pour la finir."
        )
    first, post = iteration_dir(root, 0), iteration_dir(root, na)
    out = {
        "X_prior": np.load(first / "x_current.npy"),
        "X_post": np.load(post / "x_current.npy"),
        "TC_prior": np.load(first / "TC.npy"),
        "TC_post": np.load(post / "TC.npy"),
        "G_prior": np.load(first / "G.npy"),
        "G_post": np.load(post / "G.npy"),
        "truth": None,
    }
    if truth_path is not None:
        try:
            truth = np.load(truth_path)
        except (OSError, ValueError) as e:
            raise ResultsError(f"Impossible de lire la vérité « {truth_path} » ({e}).") from None
        truth = np.asarray(truth, dtype=float).ravel()
        if truth.size != prior.size:
            raise ResultsError(
                f"La vérité « {truth_path} » contient {truth.size} valeurs, {prior.size} attendues "
                f"(une par valeur de x_current.npy, mêmes paramètres dans le même ordre)."
            )
        out["truth"] = truth
    return out


def _band(A):
    lo, med, hi = np.percentile(A, [2.5, 50, 97.5], axis=0)
    return lo, med, hi


def _rms_sigma(obs, G):
    """Écart moyen simulation/mesures en unités de sigma, par série (comme `esmda run`)."""
    res = {}
    for srs in obs.series:
        r = (G[:, obs.slices[srs.name]] - srs.values) / srs.sigma
        res[srs.name] = float(np.sqrt((r**2).mean(1)).mean())
    return res


def summary(cfg, r):
    prior, obs = cfg["prior"], cfg["donnees"]
    P, Q = prior.split(r["X_prior"]), prior.split(r["X_post"])
    T = prior.split(r["truth"][None]) if r["truth"] is not None else None
    lines = ["Paramètres : largeur de la bande à 95 %, posterior / prior (100 % = rien appris)"]
    if T is not None:
        lines[0] += "\n             et part de la vérité dans la bande à 95 % du posterior"
    for c in prior.curves:
        lo0, _, hi0 = _band(P[c.name])
        lo1, _, hi1 = _band(Q[c.name])
        ratio = np.mean((hi1 - lo1) / (hi0 - lo0))
        line = f"  {c.name:<24s} largeur {100 * ratio:5.1f} %"
        if T is not None:
            inside = np.mean((T[c.name][0] >= lo1) & (T[c.name][0] <= hi1))
            line += f"   vérité dans la bande : {100 * inside:5.1f} % des points"
        lines.append(line)
    lines.append("\nSorties : écart moyen simulation / mesures, en sigma (≈ 1 : ajusté au bruit près)")
    e0, e1 = _rms_sigma(obs, r["G_prior"]), _rms_sigma(obs, r["G_post"])
    for srs in obs.series:
        lines.append(f"  {srs.name:<24s} prior {e0[srs.name]:8.2f}   ->   posterior {e1[srs.name]:6.2f}")
    return "\n".join(lines)


def _grid(n):
    ncol = min(3, n)
    return int(np.ceil(n / ncol)), ncol


def plot_parameters(cfg, r, out_path, n_curves=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prior = cfg["prior"]
    P, Q = prior.split(r["X_prior"]), prior.split(r["X_post"])
    T = prior.split(r["truth"][None]) if r["truth"] is not None else None
    nrow, ncol = _grid(len(prior.curves))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.2 * nrow), squeeze=False)
    axs = axs.ravel()
    t_grid = cfg["grilles"]["temps"]
    for ax, c in zip(axs, prior.curves):
        lo0, _, hi0 = _band(P[c.name])
        lo1, med1, hi1 = _band(Q[c.name])
        ax.fill_between(c.grid, lo0, hi0, color="0.8", label="prior (95 %)")
        ax.fill_between(c.grid, lo1, hi1, color="tab:blue", alpha=0.35, label="posterior (95 %)")
        ax.plot(c.grid, Q[c.name][:n_curves].T, color="tab:blue", lw=0.5, alpha=0.6)
        ax.plot(c.grid, med1, color="tab:blue", lw=1.5, label="posterior (médiane)")
        if T is not None:
            ax.plot(c.grid, T[c.name][0], "k--", lw=1.5, label="vérité")
        ax.set_title(c.name)
        same = c.grid.size == t_grid.size and np.array_equal(c.grid, t_grid)
        ax.set_xlabel("temps (s)" if same else "température (K)")
        ax.legend(fontsize=8, loc="best")
    for ax in axs[len(prior.curves):]:
        ax.axis("off")
    fig.suptitle("Paramètres : prior et posterior" + (" comparés à la vérité" if T is not None else ""))
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return Path(out_path)


def plot_outputs(cfg, r, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs, t = cfg["donnees"], cfg["grilles"]["temps"]
    nrow, ncol = _grid(len(obs.series))
    fig, axs = plt.subplots(nrow, ncol, figsize=(6 * ncol, 4.2 * nrow), squeeze=False)
    axs = axs.ravel()
    for k, (ax, srs) in enumerate(zip(axs, obs.series)):
        lo0, _, hi0 = _band(r["TC_prior"][:, k])
        lo1, med1, hi1 = _band(r["TC_post"][:, k])
        ax.fill_between(t, lo0, hi0, color="0.8", label="prior simulé (95 %)")
        ax.fill_between(t, lo1, hi1, color="tab:blue", alpha=0.35, label="posterior simulé (95 %)")
        ax.plot(t, med1, color="tab:blue", lw=1.2, label="posterior simulé (médiane)")
        ax.errorbar(srs.times, srs.values, yerr=2 * srs.sigma, fmt=".", color="tab:red", ms=2, lw=0.4,
                    label=f"mesures (±2σ = {2 * srs.sigma:g} K)")
        ax.axvline(srs.times[-1], color="tab:red", ls=":", lw=0.8)
        # cadrage sur le posterior et les mesures : le prior, bien plus large, sert de fond
        y_lo = min(lo1.min(), (srs.values - 2 * srs.sigma).min())
        y_hi = max(hi1.max(), (srs.values + 2 * srs.sigma).max())
        pad = 0.08 * (y_hi - y_lo)
        ax.set_ylim(y_lo - pad, y_hi + pad)
        ax.set_title(f"{srs.name}  (y = {srs.position:g})")
        ax.set_xlabel("temps (s)"); ax.set_ylabel("température (K)")
        ax.legend(fontsize=8, loc="best")
    for ax in axs[len(obs.series):]:
        ax.axis("off")
    fig.suptitle("Sorties du code de calcul : prior et posterior simulés, et mesures (cadré sur le posterior)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return Path(out_path)
