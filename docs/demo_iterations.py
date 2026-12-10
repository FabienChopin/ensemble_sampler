"""Démonstration : ce qu'apportent plusieurs itérations ES-MDA, et ce qu'elles ne peuvent pas.

    python docs/demo_iterations.py          (~15 s ; demande matplotlib)

Tout se joue sur UN paramètre m (prior : gaussien centré réduit), un modèle d = g(m) et
UNE mesure : le posterior EXACT se calcule sur une grille (règle de Bayes), on peut donc
juger ES-MDA. Figures écrites dans docs/figures/ :

  iterations_scalaire.png   d = m + 0,3 m³ (courbe, mais monotone) : une itération (Na = 1),
                            puis les 4 pas de Na = 4, chacun dans sa colonne.
  iterations_bilan.png      même cas : ce qu'on obtient sur m, et selon Na (1 à 16).
  iterations_impossible.png d = m² : deux valeurs de m expliquent la mesure (+1,5 et −1,5).
                            ES-MDA ne bouge pas, quel que soit Na.
  iterations_exemple.png    l'exemple d'esmda (mur chauffé), 1 itération puis 4 : écart aux
                            mesures. Pas de posterior exact ici, seulement les mesures.

Une seule itération (Na = 1), c'est le « lisseur d'ensemble » (ES) : ES-MDA en un coup.
Toutes les figures utilisent la mise à jour d'esmda (esmda.core.esmda_update) telle quelle.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exemple"))
from simulateur_jouet import simulate                             # noqa: E402

from esmda.config import load_config                              # noqa: E402
from esmda.core import esmda_update                               # noqa: E402

SORTIE = ROOT / "docs" / "figures"
PRIOR, UNE, PLUSIEURS, EXACT = "0.6", "#f47230", "#257de0", "k"    # gris, orange, bleu, noir
NA = 4                                                            # « plusieurs » : comme l'exemple
NE, GRAINE = 2000, 1

COURBE = {"g": lambda m: m + 0.3 * m**3, "nom": "d = m + 0,3 m³", "d_obs": 1.5 + 0.3 * 1.5**3,
          "sigma": 0.5, "vrai": [1.5], "ylim": (-6, 9)}
IMPOSSIBLE = {"g": lambda m: m**2, "nom": "d = m²", "d_obs": 2.25, "sigma": 0.3,
              "vrai": [-1.5, 1.5], "ylim": (-1, 9)}
M = np.linspace(-3, 3, 601)                                       # axe de m des figures


def esmda_scalaire(cas, na, graine=GRAINE):
    """Les ensembles successifs (na + 1 tableaux de NE valeurs), du prior au posterior."""
    rng = np.random.default_rng(graine)
    m = rng.standard_normal((NE, 1))
    ensembles = [m[:, 0]]
    for _ in range(na):
        m = esmda_update(m, cas["g"](m), np.array([cas["d_obs"]]), np.array([cas["sigma"] ** 2]), na, rng)
        ensembles.append(m[:, 0])
    return ensembles


def posterior_exact(cas):
    """Densité exacte sur M (prior N(0, 1) × vraisemblance de la mesure), moyenne, écart-type."""
    grille = np.linspace(-5, 5, 10001)
    p = np.exp(-grille**2 / 2 - (cas["g"](grille) - cas["d_obs"]) ** 2 / (2 * cas["sigma"] ** 2))
    p /= np.trapezoid(p, grille)
    moyenne = np.trapezoid(grille * p, grille)
    return np.interp(M, grille, p), moyenne, np.sqrt(np.trapezoid((grille - moyenne) ** 2 * p, grille))


def pas(ax, ax_t, ax_m, cas, avant, apres, couleur, titre, exact):
    """Un pas ES-MDA, en trois bandes de haut en bas, sur le même axe m :

    - le plan (m, d) : les membres AVANT le pas, sur la courbe, et la droite qu'ES-MDA ajuste
      sur eux (c'est tout ce qu'il « voit » du modèle) ;
    - le trajet de quelques membres : position avant (en haut), après (en bas) ;
    - la répartition de m avant (contour gris), après (couleur), et le posterior exact (noir).
    """
    g, d_obs, sigma = cas["g"], cas["d_obs"], cas["sigma"]
    ax.axhspan(d_obs - 2 * sigma, d_obs + 2 * sigma, color="0.9", zorder=0)
    ax.plot(M, g(M), color="0.3", lw=1.5, zorder=1)
    vus = np.random.default_rng(0).choice(NE, 150, replace=False)
    ax.scatter(avant[vus], g(avant[vus]), s=8, color=PRIOR, zorder=2)
    pente = np.cov(avant, g(avant))[0, 1] / avant.var(ddof=1)
    ax.plot(M, g(avant).mean() + pente * (M - avant.mean()), color=couleur, lw=1.5, ls="--", zorder=3)
    ax.set(xlim=(M[0], M[-1]), ylim=cas["ylim"], title=titre)

    trajet = vus[:40]
    for i in trajet:
        ax_t.plot([avant[i], apres[i]], [1, 0], color=couleur, lw=0.8, alpha=0.7)
    ax_t.scatter(avant[trajet], np.ones(trajet.size), s=10, color=PRIOR, zorder=3)
    ax_t.scatter(apres[trajet], np.zeros(trajet.size), s=10, color=couleur, zorder=3)
    ax_t.set(ylim=(-0.3, 1.3), yticks=[1, 0], yticklabels=["avant", "après"])

    bins = np.linspace(M[0], M[-1], 49)
    ax_m.hist(apres, bins=bins, density=True, color=couleur, alpha=0.6)
    ax_m.hist(avant, bins=bins, density=True, histtype="step", color=PRIOR, lw=1.2)
    ax_m.plot(M, exact, color=EXACT, lw=1.2)
    ax_m.set(xlim=(M[0], M[-1]), xlabel="paramètre m", yticks=[])


def legende(fig, couleur_pas):
    """Légende commune, sous la figure."""
    h = [plt.Line2D([], [], color="0.3", lw=1.5), plt.Rectangle((0, 0), 1, 1, color="0.9"),
         plt.Line2D([], [], color=PRIOR, marker="o", ls="", ms=4),
         plt.Line2D([], [], color=couleur_pas, lw=1.5, ls="--"),
         plt.Line2D([], [], color=couleur_pas, lw=1),
         plt.Rectangle((0, 0), 1, 1, fill=False, ec=PRIOR, lw=1.2),
         plt.Rectangle((0, 0), 1, 1, color=couleur_pas, alpha=0.6), plt.Line2D([], [], color=EXACT, lw=1.2)]
    t = ["vrai modèle", "mesure ± 2σ", "membres avant le pas", "droite ajustée sur eux par ES-MDA",
         "trajet de 40 membres (avant → après)", "m avant le pas", "m après le pas", "posterior exact"]
    fig.legend(h, t, loc="lower center", ncol=4, fontsize=9, frameon=False)


def colonnes(cas, ensembles_par_colonne, couleurs, titres, titre, fichier, legende_couleur):
    n = len(titres)
    fig, axes = plt.subplots(3, n, figsize=(3.6 * n, 7.6), sharex="col",
                             gridspec_kw={"height_ratios": [3, 0.8, 1.1], "hspace": 0.1, "wspace": 0.12})
    fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.17)
    fig.suptitle(titre, fontsize=13)
    exact = posterior_exact(cas)[0]
    for j, ((avant, apres), c, t) in enumerate(zip(ensembles_par_colonne, couleurs, titres)):
        pas(axes[0, j], axes[1, j], axes[2, j], cas, avant, apres, c, t, exact)
        if j:
            for ax in axes[:2, j]:
                ax.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("sortie du code d")
    axes[2, 0].set_ylabel("répartition\nde m")
    for ax in axes[0]:
        ax.text(0.03, 0.97, cas["nom"], transform=ax.transAxes, fontsize=8, va="top", color="0.3")
    legende(fig, legende_couleur)
    fig.savefig(SORTIE / fichier, dpi=100)
    plt.close(fig)


def figure_scalaire():
    une, plusieurs = esmda_scalaire(COURBE, 1), esmda_scalaire(COURBE, NA)
    colonnes(COURBE, [(une[0], une[1])] + [(plusieurs[k], plusieurs[k + 1]) for k in range(NA)],
             [UNE] + [PLUSIEURS] * NA,
             ["Na = 1 : le seul pas"] + [f"Na = {NA} : pas {k + 1} sur {NA}" for k in range(NA)],
             f"Un modèle courbe : une itération (orange), ou {NA} petits pas (bleu)",
             "iterations_scalaire.png", PLUSIEURS)


def figure_bilan():
    exact, moy, ect = posterior_exact(COURBE)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    fig.suptitle(f"Un modèle courbe ({COURBE['nom']}) : ce qu'on obtient sur m", fontsize=13)
    bins = np.linspace(-3, 3, 61)
    ax.hist(esmda_scalaire(COURBE, 0)[0], bins=bins, density=True, color="0.85", label="prior")
    ax.hist(esmda_scalaire(COURBE, 1)[-1], bins=bins, density=True, histtype="step", lw=2, color=UNE,
            label="1 itération")
    ax.hist(esmda_scalaire(COURBE, NA)[-1], bins=bins, density=True, histtype="step", lw=2, color=PLUSIEURS,
            label=f"{NA} itérations")
    ax.plot(M, exact, color=EXACT, lw=1.5, label="posterior exact")
    ax.set(xlim=(-3, 3), xlabel="paramètre m", ylabel="densité", title=f"(a) Répartition de m ({NE} membres)")
    ax.legend(loc="upper left", fontsize=8)

    nas = [1, 2, 4, 8, 16]
    stats = [(e[-1].mean(), e[-1].std()) for e in (esmda_scalaire(COURBE, na) for na in nas)]
    ax2.axhspan(moy - ect, moy + ect, color="0.9")
    ax2.axhline(moy, color=EXACT, lw=1.2)
    ax2.text(len(nas) - 0.45, moy + ect + 0.02, f"posterior exact : {moy:.2f} ± {ect:.2f}", fontsize=8,
             ha="right", va="bottom")
    for x, (mu, s) in enumerate(stats):
        ax2.errorbar(x, mu, yerr=s, fmt="o", ms=8, color=UNE if x == 0 else PLUSIEURS, capsize=4, lw=1.5)
        ax2.text(x, mu - s - 0.03, f"{mu:.2f}\n± {s:.2f}", fontsize=8, ha="center", va="top")
    ax2.set_xticks(range(len(nas)), [str(n) for n in nas])
    ax2.set(xlim=(-0.5, len(nas) - 0.4), ylim=(0.45, 1.75), xlabel="nombre d'itérations Na",
            ylabel="m : moyenne ± écart-type", title="(b) Selon le nombre d'itérations")
    fig.savefig(SORTIE / "iterations_bilan.png", dpi=100)
    plt.close(fig)
    return dict(zip(nas, stats)), (moy, ect)


def figure_impossible():
    e = esmda_scalaire(IMPOSSIBLE, NA)
    colonnes(IMPOSSIBLE, [(e[k], e[k + 1]) for k in range(NA)], [PLUSIEURS] * NA,
             [f"pas {k + 1} sur {NA} : rien ne bouge" for k in range(NA)],
             "Un cas hors de portée : m = +1,5 et m = −1,5 expliquent la mesure aussi bien\n"
             "La droite ajustée est plate : ES-MDA ne voit aucun lien entre m et d, et ne bouge pas",
             "iterations_impossible.png", PLUSIEURS)
    ecart = np.sqrt(np.mean((IMPOSSIBLE["g"](e[-1]) - IMPOSSIBLE["d_obs"]) ** 2)) / IMPOSSIBLE["sigma"]
    return e[-1].mean(), e[-1].std(), ecart


def esmda_exemple(cfg, na):
    """L'exemple d'esmda, en mémoire (même tirage et mêmes mises à jour que `esmda run`)."""
    s, prior, obs = cfg["esmda"], cfg["prior"], cfg["sorties"]
    m = prior.sample_m(s["membres"], np.random.default_rng([s["graine"], 0]))
    for k in range(na + 1):
        d = obs.d_from_sorties(simulate(prior.to_physical(m), s["membres"]), s["membres"])
        if k < na:
            m = esmda_update(m, d, obs.d_obs, obs.C_D, na, np.random.default_rng([s["graine"], k + 1]))
    return d


def figure_exemple():
    cfg = load_config(ROOT / "exemple" / "config.yaml")
    obs = cfg["sorties"]
    d = {1: esmda_exemple(cfg, 1), NA: esmda_exemple(cfg, NA)}
    ecarts = {na: obs.misfit(dn) for na, dn in d.items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.4]})
    fig.suptitle("L'exemple d'esmda (mur chauffé) : 1 itération ou 4", fontsize=13)

    noms = [s.name for s in obs.series]
    x = np.arange(len(noms))
    for decal, na, c in ((-0.2, 1, UNE), (0.2, NA, PLUSIEURS)):
        v = [ecarts[na][n] for n in noms]
        a1.bar(x + decal, v, width=0.38, color=c, label=f"{na} itération{'s' if na > 1 else ''}")
        for xi, vi in zip(x + decal, v):
            a1.text(xi, vi + 0.04, f"{vi:.1f}", ha="center", fontsize=8)
    a1.axhline(1.0, color=EXACT, lw=0.8, ls="--", label="1 : ajusté au bruit de mesure près")
    a1.set_xticks(x, [n.replace("_", "\n", 1).replace("_", " ") for n in noms], fontsize=8)
    a1.set(ylabel="écart moyen aux mesures (en σ)", title="(a) Écart des calculs du posterior aux mesures")
    a1.legend(fontsize=8, loc="upper left")

    serie = max(noms, key=lambda n: ecarts[1][n])                 # la plus mal ajustée en 1 itération
    s = next(s for s in obs.series if s.name == serie)
    sl = obs.slices[serie]
    for na, c in ((1, UNE), (NA, PLUSIEURS)):
        lo, hi = np.percentile(d[na][:, sl], [2.5, 97.5], axis=0)
        a2.fill_between(s.x, lo - s.values, hi - s.values, color=c, alpha=0.35,
                        label=f"posterior, {na} itération{'s' if na > 1 else ''} (95 % des membres)")
    a2.errorbar(s.x[::10], np.zeros_like(s.x[::10]), yerr=2 * s.sigma[::10], fmt="none", color=EXACT,
                lw=0.8, capsize=2, label="mesures ± 2σ (une sur 10)")
    a2.axhline(0, color=EXACT, lw=0.8)
    a2.set(xlabel="temps (s)", ylabel="calcul − mesure (K)",
           title=f"(b) {serie.replace('_', ' ')} : calculs du posterior, moins la mesure")
    a2.legend(fontsize=8, loc="best")
    fig.savefig(SORTIE / "iterations_exemple.png", dpi=100)
    return ecarts


if __name__ == "__main__":
    figure_scalaire()
    stats, exact = figure_bilan()
    print(f"Modèle courbe : exact {exact[0]:.2f} ± {exact[1]:.2f} ; "
          + " ; ".join(f"Na = {na} : {mu:.2f} ± {s:.2f}" for na, (mu, s) in stats.items()))
    mu, s, ecart = figure_impossible()
    print(f"Cas impossible (d = m²), Na = {NA} : m = {mu:.2f} ± {s:.2f}, écart à la mesure {ecart:.1f} σ "
          f"(exact : deux bosses en ±1,5)")
    for na, e in figure_exemple().items():
        print(f"Exemple, Na = {na} : " + ", ".join(f"{n} {v:.2f} σ" for n, v in e.items()))
    print(f"Figures dans {SORTIE}")
