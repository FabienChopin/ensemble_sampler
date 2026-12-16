"""Demonstration: a limit of ES-MDA (small ensemble) and its remedy.

The remedy is localisation. Both are shown on cases where the exact answer
is known.

    python docs/demo_limites.py      (a few seconds; needs matplotlib)

Figures written to docs/figures/:

  limites_petit_ensemble.png  60 parameters, 50 of which have no effect at
                              all on the measurements. Their exact
                              posterior is their prior. With 30 members,
                              ES-MDA tightens and shifts them anyway; with
                              1000, it does not.
  limites_localisation.png    the remedy, localisation, on a surface
                              temperature T_s(t) seen by a thermocouple
                              that dies at 30 s: causality says which
                              values of T_s each measurement can move.

The small ensemble uses the esmda update (esmda.core.esmda_update) as is;
localisation uses the same formula with a weight per (parameter,
measurement) pair, which esmda does not have.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from esmda.core import esmda_update  # noqa: E402

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
FEW, MANY, EXACT = "#f47230", "#257de0", "k"  # orange, blue, black
NA = 4

# Small ensemble: 10 parameters measured directly (d_k = m_k, noise SIGMA),
# 50 useless.
USEFUL, USELESS, SIGMA = 10, 50, 0.3


def small_ensemble(ne, seed=1):
    """Return the prior and posterior, (Ne, 60).

    d = the first 10 parameters, measured.
    """
    truth = np.random.default_rng(99).standard_normal(USEFUL)
    d_obs = truth + SIGMA * np.random.default_rng(98).standard_normal(USEFUL)
    rng = np.random.default_rng(seed)
    m = prior = rng.standard_normal((ne, USEFUL + USELESS))
    for _ in range(NA):
        m = esmda_update(
            m, m[:, :USEFUL], d_obs, np.full(USEFUL, SIGMA**2), NA, rng
        )
    return prior, m


def _plot_why(a, results):
    """Panel (a): in the prior, ES-MDA fits a line between each pair."""
    for ne, color, label in (
        (30, FEW, "30 membres"),
        (1000, MANY, "1000 membres"),
    ):
        prior = results[ne][0]
        # measurement 1, and a useless parameter
        x, y = prior[:, 0], prior[:, USEFUL]
        r = np.corrcoef(x, y)[0, 1]
        a.scatter(
            x,
            y,
            s=14 if ne == 30 else 3,
            color=color,
            alpha=0.9 if ne == 30 else 0.25,
            zorder=3 - ne // 1000,
        )
        slope = np.cov(x, y)[0, 1] / x.var(ddof=1)
        a.plot(
            [-3, 3],
            [y.mean() - 3 * slope, y.mean() + 3 * slope],
            color=color,
            lw=2,
            label=f"{label} : droite ajustée, corrélation {r:+.2f}",
        )
    a.set(
        xlim=(-3, 3),
        ylim=(-3, 3),
        xlabel="sortie calculée d₁ (pilotée par le paramètre 1)",
        ylabel="paramètre inutile n° 1",
        title="(a) Dans le prior : un lien qui n'existe pas,\nmais que 30 "
        "points font apparaître par hasard",
    )
    a.legend(fontsize=8, loc="upper left")


def _plot_useless(b, results):
    """Panel (b): the result on the 50 useless parameters."""
    i = np.arange(1, USELESS + 1)
    b.axhspan(
        -1.96,
        1.96,
        color="0.9",
        label="réponse exacte (= prior) : 95 % des valeurs",
    )
    for ne, color, dx in ((30, FEW, -0.17), (1000, MANY, 0.17)):
        post = results[ne][1][:, USEFUL:]
        lo, hi = np.percentile(post, [2.5, 97.5], axis=0)
        b.vlines(
            i + dx,
            lo,
            hi,
            color=color,
            lw=2,
            label=f"ES-MDA, {ne} membres : 95 % des membres",
        )
        b.scatter(i + dx, post.mean(0), s=10, color=color, zorder=3)
    b.axhline(0, color=EXACT, lw=0.8)
    b.set(
        xlim=(0, USELESS + 1),
        ylim=(-4.5, 4.5),
        xlabel="paramètre inutile n° (point : moyenne)",
        ylabel="valeur",
        title="(b) Après 4 itérations, les 50 paramètres inutiles :\n"
        "à 30 membres, resserrés et déplacés sans raison",
    )
    b.legend(
        fontsize=8,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.13),
        frameon=False,
    )


def _plot_worst(c, results):
    """Panel (c): the worst useless parameter, at 30 members."""
    post30 = results[30][1][:, USEFUL:]
    worst = int(np.argmax(np.abs(post30.mean(0)) + 1 - post30.std(0)))
    xs = np.linspace(-4, 4, 400)
    c.hist(
        post30[:, worst],
        bins=np.linspace(-4, 4, 33),
        density=True,
        color=FEW,
        alpha=0.6,
        label="ES-MDA, 30 membres",
    )
    c.hist(
        results[1000][1][:, USEFUL + worst],
        bins=np.linspace(-4, 4, 33),
        density=True,
        histtype="step",
        color=MANY,
        lw=1.5,
        label="ES-MDA, 1000 membres",
    )
    c.plot(
        xs,
        np.exp(-(xs**2) / 2) / np.sqrt(2 * np.pi),
        color=EXACT,
        lw=1.5,
        label="réponse exacte (= prior)",
    )
    c.set(
        xlim=(-4, 4),
        xlabel="valeur",
        yticks=[],
        title=f"(c) Le paramètre inutile n° {worst + 1} :\nES-MDA, à 30 "
        f"membres, en est « sûr » à tort",
    )
    c.legend(fontsize=8, loc="upper left")


def plot_small_ensemble():
    """Write limites_petit_ensemble.png.

    Returns:
        {Ne: (mean std of the useless parameters, min std, largest shift)}.
    """
    results = {ne: small_ensemble(ne) for ne in (30, 1000)}
    fig, (a, b, c) = plt.subplots(
        1,
        3,
        figsize=(16, 5.4),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.6, 1]},
    )
    fig.suptitle(
        f"{USEFUL} paramètres mesurés, {USELESS} paramètres SANS AUCUN "
        f"EFFET sur les mesures : leur réponse exacte est leur prior",
        fontsize=12,
    )
    _plot_why(a, results)
    _plot_useless(b, results)
    _plot_worst(c, results)
    fig.savefig(OUTPUT / "limites_petit_ensemble.png", dpi=100)
    plt.close(fig)
    s30, s1000 = (results[ne][1][:, USEFUL:] for ne in (30, 1000))
    return {
        ne: (s.std(0).mean(), s.std(0).min(), np.abs(s.mean(0)).max())
        for ne, s in ((30, s30), (1000, s1000))
    }


# Localisation: T_s(t) = 1000 + 50 m(t), m correlated Gaussian (Gaussian
# kernel, length L_CORR), on 0-60 s; a thermocouple responds with a delay
# TAU to the PAST of T_s; one measurement per second until 30 s (it dies),
# noise SIGMA_TC. Linear model: the exact posterior is known.
T = np.arange(0.0, 60.01, 0.5)
T_MEAS = np.arange(1.0, 30.01, 1.0)
L_CORR, TAU, SIGMA_TC, T0, SPREAD = 4.0, 2.0, 2.0, 1000.0, 50.0


def gaspari_cohn(r):
    """Return a weight decreasing smoothly from 1 (r = 0) to 0 (r ≥ 2).

    The classic weight function for localisation.
    """
    r = np.abs(r)
    w = np.zeros_like(r)
    a, b = r <= 1, (r > 1) & (r < 2)
    w[a] = (
        -(r[a] ** 5) / 4
        + r[a] ** 4 / 2
        + 5 / 8 * r[a] ** 3
        - 5 / 3 * r[a] ** 2
        + 1
    )
    w[b] = (
        r[b] ** 5 / 12
        - r[b] ** 4 / 2
        + 5 / 8 * r[b] ** 3
        + 5 / 3 * r[b] ** 2
        - 5 * r[b]
        + 4
        - 2 / (3 * r[b])
    )
    return w


def thermocouple_case():
    """Return (C, G, d_obs) of the thermocouple case."""
    C = np.exp(-0.5 * ((T[:, None] - T[None, :]) / L_CORR) ** 2)
    C = C + 1e-8 * np.eye(T.size)
    G = np.where(
        T[None, :] <= T_MEAS[:, None],
        np.exp(-(T_MEAS[:, None] - T[None, :]) / TAU),
        0.0,
    )
    # d = T0 + G m: weighted mean of the past.
    G = SPREAD * G / G.sum(1, keepdims=True)
    rng = np.random.default_rng(5)
    m_true = np.linalg.cholesky(C) @ rng.standard_normal(T.size)
    d_obs = T0 + G @ m_true + SIGMA_TC * rng.standard_normal(T_MEAS.size)
    return C, G, d_obs


def localised_update(m, d, d_obs, C_D, alpha, rng, weights):
    """Return the ES-MDA update with the gain K multiplied by the weights.

    K is (parameters × measurements), multiplied element-wise.
    """
    ne = m.shape[0]
    d_uc = d_obs + np.sqrt(alpha * C_D) * rng.standard_normal(d.shape)
    dM, dD = m - m.mean(0), d - d.mean(0)
    K = (dM.T @ dD) @ np.linalg.inv(
        dD.T @ dD + (ne - 1) * alpha * np.diag(C_D)
    )
    return m + (d_uc - d) @ (K * weights.T).T


def plot_localisation():
    """Write limites_localisation.png.

    Returns:
        ({variant: (std after 40 s, std between 30 and 40 s)}, exact std).
    """
    C, G, d_obs = thermocouple_case()
    C_D = np.full(T_MEAS.size, SIGMA_TC**2)
    gain = C @ G.T @ np.linalg.inv(G @ C @ G.T + np.diag(C_D))
    exact_mean = T0 + SPREAD * gain @ (d_obs - T0)
    exact_std = SPREAD * np.sqrt(np.clip(np.diag(C - gain @ G @ C), 0, None))
    # > 0: T_s after the time of the measurement.
    delay = T[None, :] - T_MEAS[:, None]
    variants = [
        ("1000 membres, sans localisation", 1000, np.ones_like(delay)),
        ("30 membres, sans localisation", 30, np.ones_like(delay)),
        ("30 membres, causalité stricte", 30, (delay <= 0).astype(float)),
        (
            "30 membres, causalité + marge",
            30,
            np.where(delay <= 0, 1.0, gaspari_cohn(delay / L_CORR)),
        ),
    ]
    L = np.linalg.cholesky(C)
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(17, 7.4),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    fig.suptitle(
        "Température de surface T_s(t) vue par un thermocouple qui meurt à "
        "30 s : la localisation par la causalité",
        fontsize=13,
    )
    summary = {}
    for j, (title, ne, weights) in enumerate(variants):
        rng = np.random.default_rng(1)
        m = rng.standard_normal((ne, T.size)) @ L.T
        for _ in range(NA):
            m = localised_update(
                m, T0 + m @ G.T, d_obs, C_D, NA, rng, weights
            )
        Ts = T0 + SPREAD * m
        ax = axes[0, j]
        ax.fill_between(
            T,
            exact_mean - 1.96 * exact_std,
            exact_mean + 1.96 * exact_std,
            color="0.85",
            label="réponse exacte (95 %)",
        )
        ax.plot(T, exact_mean, color=EXACT, lw=1)
        lo, hi = np.percentile(Ts, [2.5, 97.5], axis=0)
        color = MANY if ne == 1000 else FEW
        ax.plot(
            T, lo, color=color, lw=1.5, label=f"ES-MDA, {ne} membres (95 %)"
        )
        ax.plot(T, hi, color=color, lw=1.5)
        ax.axvline(30, color=EXACT, lw=0.8, ls=":")
        ax.set(ylim=(870, 1130), title=title)
        ax.legend(fontsize=8, loc="lower left")
        ax.text(
            29,
            1122,
            "le thermocouple\nmeurt ici →",
            fontsize=8,
            ha="right",
            va="top",
        )
        summary[title] = (
            Ts[:, T > 40].std(0).mean() / SPREAD,
            Ts[:, (T > 30) & (T <= 40)].std(0).mean() / SPREAD,
        )

        ax = axes[1, j]
        ax.imshow(
            weights,
            origin="lower",
            aspect="auto",
            cmap="Blues",
            vmin=0,
            vmax=1,
            extent=(T[0], T[-1], T_MEAS[0] - 0.5, T_MEAS[-1] + 0.5),
        )
        ax.plot([0, 30], [0, 30], color=EXACT, lw=0.8, ls="--")
        ax.set(xlabel="instant t de T_s(t) (s)", xlim=(0, 60))
    axes[0, 0].set_ylabel("T_s (K)")
    axes[1, 0].set_ylabel(
        "instant de la mesure (s)\n(bleu : peut faire bouger T_s,\nblanc : "
        "n'y touche pas)"
    )
    fig.savefig(OUTPUT / "limites_localisation.png", dpi=100)
    plt.close(fig)
    return summary, exact_std


if __name__ == "__main__":
    for ne, (s, smin, dmax) in plot_small_ensemble().items():
        print(
            f"Petit ensemble, Ne = {ne} : écart-type moyen des inutiles "
            f"{s:.2f} (min {smin:.2f}, exact 1), plus grand déplacement "
            f"{dmax:.2f} (exact 0)"
        )
    summary, std = plot_localisation()
    print(
        f"Localisation, écart-type de T_s / 50 K : exact "
        f"{std[T > 40].mean() / SPREAD:.2f} après 40 s, "
        f"{std[(T > 30) & (T <= 40)].mean() / SPREAD:.2f} entre 30 et 40 s"
    )
    for title, (after40, between) in summary.items():
        print(
            f"  {title} : {after40:.2f} après 40 s, {between:.2f} entre 30 "
            f"et 40 s"
        )
    print(f"Figures dans {OUTPUT}")
