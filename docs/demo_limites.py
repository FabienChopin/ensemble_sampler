"""Démonstration : une limite d'ES-MDA (le petit ensemble) et son remède (la localisation),
sur des cas où la réponse exacte est connue.

    python docs/demo_limites.py          (quelques secondes ; demande matplotlib)

Figures écrites dans docs/figures/ :

  limites_petit_ensemble.png  60 paramètres, dont 50 sans aucun effet sur les mesures.
                              Leur posterior exact est leur prior. Avec 30 membres, ES-MDA
                              les resserre et les déplace quand même ; avec 1000, non.
  limites_localisation.png    le remède, la localisation, sur une température de surface
                              T_s(t) vue par un thermocouple qui meurt à 30 s : la causalité
                              dit quelles valeurs de T_s chaque mesure peut faire bouger.

Le petit ensemble utilise la mise à jour d'esmda (esmda.core.esmda_update) telle quelle ; la
localisation, la même formule avec un poids par couple (paramètre, mesure), qu'esmda n'a pas.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

from esmda.core import esmda_update                               # noqa: E402

SORTIE = Path(__file__).resolve().parents[1] / "docs" / "figures"
PEU, BEAUCOUP, EXACT = "#f47230", "#257de0", "k"                   # orange, bleu, noir
NA = 4

# Petit ensemble : 10 paramètres mesurés directement (d_k = m_k, bruit SIGMA), 50 inutiles.
UTILES, INUTILES, SIGMA = 10, 50, 0.3


def petit_ensemble(ne, graine=1):
    """Prior et posterior (Ne, 60) ; d = les 10 premiers paramètres, mesurés."""
    vrai = np.random.default_rng(99).standard_normal(UTILES)
    d_obs = vrai + SIGMA * np.random.default_rng(98).standard_normal(UTILES)
    rng = np.random.default_rng(graine)
    m = prior = rng.standard_normal((ne, UTILES + INUTILES))
    for _ in range(NA):
        m = esmda_update(m, m[:, :UTILES], d_obs, np.full(UTILES, SIGMA**2), NA, rng)
    return prior, m


def figure_petit_ensemble():
    resultats = {ne: petit_ensemble(ne) for ne in (30, 1000)}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 5.4), layout="constrained",
                                  gridspec_kw={"width_ratios": [1, 1.6, 1]})
    fig.suptitle(f"{UTILES} paramètres mesurés, {INUTILES} paramètres SANS AUCUN EFFET sur les mesures : "
                 "leur réponse exacte est leur prior", fontsize=12)

    # (a) pourquoi : dans le prior, ES-MDA ajuste une droite entre chaque paramètre et chaque mesure.
    for ne, c_, ax_label in ((30, PEU, "30 membres"), (1000, BEAUCOUP, "1000 membres")):
        prior = resultats[ne][0]
        x, y = prior[:, 0], prior[:, UTILES]                     # mesure 1, et un paramètre inutile
        r = np.corrcoef(x, y)[0, 1]
        a.scatter(x, y, s=14 if ne == 30 else 3, color=c_, alpha=0.9 if ne == 30 else 0.25, zorder=3 - ne // 1000)
        pente = np.cov(x, y)[0, 1] / x.var(ddof=1)
        a.plot([-3, 3], [y.mean() - 3 * pente, y.mean() + 3 * pente], color=c_, lw=2,
               label=f"{ax_label} : droite ajustée, corrélation {r:+.2f}")
    a.set(xlim=(-3, 3), ylim=(-3, 3), xlabel="sortie calculée d₁ (pilotée par le paramètre 1)",
          ylabel="paramètre inutile n° 1",
          title="(a) Dans le prior : un lien qui n'existe pas,\nmais que 30 points font apparaître par hasard")
    a.legend(fontsize=8, loc="upper left")

    # (b) le résultat sur les 50 paramètres inutiles.
    i = np.arange(1, INUTILES + 1)
    b.axhspan(-1.96, 1.96, color="0.9", label="réponse exacte (= prior) : 95 % des valeurs")
    for ne, c_, dx in ((30, PEU, -0.17), (1000, BEAUCOUP, 0.17)):
        post = resultats[ne][1][:, UTILES:]
        lo, hi = np.percentile(post, [2.5, 97.5], axis=0)
        b.vlines(i + dx, lo, hi, color=c_, lw=2, label=f"ES-MDA, {ne} membres : 95 % des membres")
        b.scatter(i + dx, post.mean(0), s=10, color=c_, zorder=3)
    b.axhline(0, color=EXACT, lw=0.8)
    b.set(xlim=(0, INUTILES + 1), ylim=(-4.5, 4.5), xlabel="paramètre inutile n° (point : moyenne)",
          ylabel="valeur",
          title="(b) Après 4 itérations, les 50 paramètres inutiles :\n"
                "à 30 membres, resserrés et déplacés sans raison")
    b.legend(fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.13), frameon=False)

    # (c) le pire paramètre inutile, à 30 membres.
    post30 = resultats[30][1][:, UTILES:]
    pire = int(np.argmax(np.abs(post30.mean(0)) + 1 - post30.std(0)))
    xs = np.linspace(-4, 4, 400)
    c.hist(post30[:, pire], bins=np.linspace(-4, 4, 33), density=True, color=PEU, alpha=0.6,
           label="ES-MDA, 30 membres")
    c.hist(resultats[1000][1][:, UTILES + pire], bins=np.linspace(-4, 4, 33), density=True, histtype="step",
           color=BEAUCOUP, lw=1.5, label="ES-MDA, 1000 membres")
    c.plot(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), color=EXACT, lw=1.5, label="réponse exacte (= prior)")
    c.set(xlim=(-4, 4), xlabel="valeur", yticks=[],
          title=f"(c) Le paramètre inutile n° {pire + 1} :\nES-MDA, à 30 membres, en est « sûr » à tort")
    c.legend(fontsize=8, loc="upper left")
    fig.savefig(SORTIE / "limites_petit_ensemble.png", dpi=100)
    plt.close(fig)
    s30, s1000 = (resultats[ne][1][:, UTILES:] for ne in (30, 1000))
    return {ne: (s.std(0).mean(), s.std(0).min(), np.abs(s.mean(0)).max()) for ne, s in ((30, s30), (1000, s1000))}


# Localisation : T_s(t) = 1000 + 50 m(t), m gaussien corrélé (noyau gaussien, longueur L_CORR),
# sur 0-60 s ; un thermocouple répond avec un retard TAU au PASSÉ de T_s ; une mesure par
# seconde jusqu'à 30 s (il meurt), bruit SIGMA_TC. Modèle linéaire : posterior exact connu.
T = np.arange(0.0, 60.01, 0.5)
T_MES = np.arange(1.0, 30.01, 1.0)
L_CORR, TAU, SIGMA_TC, T0, ECART = 4.0, 2.0, 2.0, 1000.0, 50.0


def gaspari_cohn(r):
    """Poids qui décroît de 1 (r = 0) à 0 (r ≥ 2), en douceur : le classique de la localisation."""
    r = np.abs(r)
    w = np.zeros_like(r)
    a, b = r <= 1, (r > 1) & (r < 2)
    w[a] = -r[a]**5 / 4 + r[a]**4 / 2 + 5 / 8 * r[a]**3 - 5 / 3 * r[a]**2 + 1
    w[b] = r[b]**5 / 12 - r[b]**4 / 2 + 5 / 8 * r[b]**3 + 5 / 3 * r[b]**2 - 5 * r[b] + 4 - 2 / (3 * r[b])
    return w


def cas_thermocouple():
    C = np.exp(-0.5 * ((T[:, None] - T[None, :]) / L_CORR) ** 2) + 1e-8 * np.eye(T.size)
    G = np.where(T[None, :] <= T_MES[:, None], np.exp(-(T_MES[:, None] - T[None, :]) / TAU), 0.0)
    G = ECART * G / G.sum(1, keepdims=True)                      # d = T0 + G m : moyenne pondérée du passé
    rng = np.random.default_rng(5)
    m_vrai = np.linalg.cholesky(C) @ rng.standard_normal(T.size)
    d_obs = T0 + G @ m_vrai + SIGMA_TC * rng.standard_normal(T_MES.size)
    return C, G, d_obs


def maj_localisee(m, d, d_obs, C_D, alpha, rng, poids):
    """La mise à jour ES-MDA, gain K (paramètres × mesures) multiplié terme à terme par les poids."""
    ne = m.shape[0]
    d_uc = d_obs + np.sqrt(alpha * C_D) * rng.standard_normal(d.shape)
    dM, dD = m - m.mean(0), d - d.mean(0)
    K = (dM.T @ dD) @ np.linalg.inv(dD.T @ dD + (ne - 1) * alpha * np.diag(C_D))
    return m + (d_uc - d) @ (K * poids.T).T


def figure_localisation():
    C, G, d_obs = cas_thermocouple()
    C_D = np.full(T_MES.size, SIGMA_TC**2)
    gain = C @ G.T @ np.linalg.inv(G @ C @ G.T + np.diag(C_D))
    moy_exacte = T0 + ECART * gain @ (d_obs - T0)
    et_exact = ECART * np.sqrt(np.clip(np.diag(C - gain @ G @ C), 0, None))
    retard = T[None, :] - T_MES[:, None]                         # > 0 : T_s après l'instant de la mesure
    variantes = [
        ("1000 membres, sans localisation", 1000, np.ones_like(retard)),
        ("30 membres, sans localisation", 30, np.ones_like(retard)),
        ("30 membres, causalité stricte", 30, (retard <= 0).astype(float)),
        ("30 membres, causalité + marge", 30, np.where(retard <= 0, 1.0, gaspari_cohn(retard / L_CORR))),
    ]
    L = np.linalg.cholesky(C)
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.4), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [2.2, 1]})
    fig.suptitle("Température de surface T_s(t) vue par un thermocouple qui meurt à 30 s : la localisation "
                 "par la causalité", fontsize=13)
    bilan = {}
    for j, (titre, ne, poids) in enumerate(variantes):
        rng = np.random.default_rng(1)
        m = rng.standard_normal((ne, T.size)) @ L.T
        for _ in range(NA):
            m = maj_localisee(m, T0 + m @ G.T, d_obs, C_D, NA, rng, poids)
        Ts = T0 + ECART * m
        ax = axes[0, j]
        ax.fill_between(T, moy_exacte - 1.96 * et_exact, moy_exacte + 1.96 * et_exact, color="0.85",
                        label="réponse exacte (95 %)")
        ax.plot(T, moy_exacte, color=EXACT, lw=1)
        lo, hi = np.percentile(Ts, [2.5, 97.5], axis=0)
        c_ = BEAUCOUP if ne == 1000 else PEU
        ax.plot(T, lo, color=c_, lw=1.5, label=f"ES-MDA, {ne} membres (95 %)")
        ax.plot(T, hi, color=c_, lw=1.5)
        ax.axvline(30, color=EXACT, lw=0.8, ls=":")
        ax.set(ylim=(870, 1130), title=titre)
        ax.legend(fontsize=8, loc="lower left")
        ax.text(29, 1122, "le thermocouple\nmeurt ici →", fontsize=8, ha="right", va="top")
        bilan[titre] = (Ts[:, T > 40].std(0).mean() / ECART, Ts[:, (T > 30) & (T <= 40)].std(0).mean() / ECART)

        ax = axes[1, j]
        ax.imshow(poids, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=1,
                  extent=(T[0], T[-1], T_MES[0] - 0.5, T_MES[-1] + 0.5))
        ax.plot([0, 30], [0, 30], color=EXACT, lw=0.8, ls="--")
        ax.set(xlabel="instant t de T_s(t) (s)", xlim=(0, 60))
    axes[0, 0].set_ylabel("T_s (K)")
    axes[1, 0].set_ylabel("instant de la mesure (s)\n(bleu : peut faire bouger T_s,\nblanc : n'y touche pas)")
    fig.savefig(SORTIE / "limites_localisation.png", dpi=100)
    plt.close(fig)
    return bilan, et_exact


if __name__ == "__main__":
    for ne, (s, smin, dmax) in figure_petit_ensemble().items():
        print(f"Petit ensemble, Ne = {ne} : écart-type moyen des inutiles {s:.2f} (min {smin:.2f}, exact 1), "
              f"plus grand déplacement {dmax:.2f} (exact 0)")
    bilan, et = figure_localisation()
    print(f"Localisation, écart-type de T_s / 50 K : exact {et[T > 40].mean() / ECART:.2f} après 40 s, "
          f"{et[(T > 30) & (T <= 40)].mean() / ECART:.2f} entre 30 et 40 s")
    for titre, (apres40, entre) in bilan.items():
        print(f"  {titre} : {apres40:.2f} après 40 s, {entre:.2f} entre 30 et 40 s")
    print(f"Figures dans {SORTIE}")
