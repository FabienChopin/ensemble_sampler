"""Construit docs/rapport_cas_litterature.html à partir du rapport Markdown (source unique).

    python docs/construire_rapport_html.py

Bibliothèque standard seulement. Le Markdown reste la référence : modifier le .md, puis relancer.
La page lit ses figures dans docs/figures/ (chemins relatifs).
"""
import html
import re
from pathlib import Path

ICI = Path(__file__).resolve().parent
SOURCE = ICI / "rapport_cas_litterature.md"
CIBLE = ICI / "rapport_cas_litterature.html"

# Figures conservées (copiées depuis les dossiers de résultats) : (fichier, légende).
FIG_CAS = {
    1: [("evensen_non_lineaire_parametres.png",
         "Cas non linéaire : prior N(1, 1) (gris) et posterior d'esmda (bleu), Ne = 2000.")],
    4: [("geertsma_parametres.png",
         "Les 5 paramètres, prior uniforme (gris) et posterior (bleu), 100 membres : la profondeur "
         "et le rayon sont contraints, cm et nu beaucoup moins.")],
    5: [("reservoir_2d_sorties.png",
         "Pression au puits : prior (gris), posterior (bleu) et 11 mesures. L'ajustement est bon…"),
        ("reservoir_2d_parametres.png",
         "… mais le champ, tracé comme une « courbe » sur le numéro de cellule (750 points), ne se lit "
         "pas : la vérité (tirets) zigzague d'une ligne de la grille à l'autre.")],
}
FIG_INCIDENT = {
    2: [("geertsma_check.png",
          "Figure de esmda check : à droite, les 441 mesures d'une grille 2D dépliées par numéro de "
          "point, en dents de scie."),
         ("geertsma_sorties.png",
          "Figure des sorties : même dépliage ; les « courbes » prior et posterior relient des "
          "points sans voisinage physique.")],
    5: [("reservoir_2d_comparaison.png",
          "À gauche : corrélation avec la cellule (15, 12) dans le prior de l'exemple (une tache) et "
          "dans le prior esmda (une bande horizontale). À droite : moyenne posterior de dageo et "
          "d'esmda ; celle d'esmda est rayée."),
         ("reservoir_2d_check.png",
          "Figure de esmda check : le champ 2D vu comme une courbe de 750 points.")],
    7: [("regression_check.png",
          "Figure de esmda check : 25 coefficients indépendants reliés comme une courbe, et les "
          "100 observations placées sur leur numéro.")],
    8: [("theis_parametres.png",
          "Theis, histogrammes de results : le posterior de T et de S (bleu) n'est qu'un trait, "
          "120 fois plus étroit que le prior."),
         ("theis_correlations.png",
          "Theis, nuage de points T / S : le posterior est une tache en bas à droite ; la "
          "dépendance entre T et S ne se voit pas.")]
}
FIG_PERDUE = {
    "cas": {2: "polynôme", 3: "oscillateur", 7: "Theis"},
    "incident": set(),
}
GRAVITES = ("bloquant", "bug", "friction", "détail")


# ---------------------------------------------------------------- Markdown -> HTML (sous-ensemble)
def inline(t):
    parts = re.split(r"(`[^`]+`)", t)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append(f"<code>{html.escape(p[1:-1])}</code>")
            continue
        p = html.escape(p, quote=False)
        p = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", p)
        p = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", p)
        p = re.sub(r"\bgithub\.com/[\w.-]+/[\w.-]+",
                   lambda m: f'<a href="https://{m.group(0)}">{m.group(0)}</a>', p)
        p = re.sub(r"\b([Ii]ncidents?) (\d+(?:(?:, | et | ou | à )\d+)*)",
                   lambda m: m.group(1) + " " + re.sub(r"\d+", lambda n: f'<a class="ref" href="#incident-{n.group(0)}">{n.group(0)}</a>', m.group(2)), p)
        p = re.sub(r"\b([Cc]as) (\d)\b(?! *:)", lambda m: f'{m.group(1)} <a class="ref" href="#cas-{m.group(2)}">{m.group(2)}</a>', p)
        out.append(p)
    return "".join(out)


ITEM = re.compile(r"^([-*]|\d+\.) (.*)$")


def blocs(lignes):
    out, i = [], 0
    while i < len(lignes):
        l = lignes[i]
        if not l.strip():
            i += 1
        elif l.startswith("|"):
            j = i
            while j < len(lignes) and lignes[j].startswith("|"):
                j += 1
            out.append(table(lignes[i:j]))
            i = j
        elif l.strip() == "---":
            i += 1
        elif ITEM.match(l):
            ordonne = l[0].isdigit()
            items = []
            while i < len(lignes) and (m := ITEM.match(lignes[i])) and m.group(1)[0].isdigit() == ordonne:
                corps, i = [m.group(2)], i + 1
                while i < len(lignes) and (not lignes[i].strip() or lignes[i].startswith("  ")):
                    corps.append(lignes[i])
                    i += 1
                while corps and not corps[-1].strip():
                    corps.pop()
                reste = [c for c in corps[1:] if c.strip()]
                retrait = min((len(c) - len(c.lstrip()) for c in reste), default=0)
                corps = [corps[0]] + [c[retrait:] for c in corps[1:]]
                contenu = blocs(corps)
                if contenu.count("<p>") == 1 and contenu.startswith("<p>"):
                    contenu = contenu[3:].replace("</p>", "", 1)
                items.append(f"<li>{contenu}</li>")
                while i < len(lignes) and not lignes[i].strip():
                    i += 1
            tag = "ol" if ordonne else "ul"
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
        else:
            j = i
            while j < len(lignes) and lignes[j].strip() and not lignes[j].startswith("|") and not ITEM.match(lignes[j]):
                j += 1
            out.append(f"<p>{inline(' '.join(x.strip() for x in lignes[i:j]))}</p>")
            i = j
    return "".join(out)


def cellules(l):
    return [c.strip() for c in l.strip().strip("|").split("|")]


def table(lignes):
    tete = cellules(lignes[0])
    corps = [cellules(l) for l in lignes[2:]]
    num = [all(re.fullmatch(r"[−+\-]?[\d\s,.]+(e-?\d+)?|—", r[k]) for r in corps if k < len(r)) for k in range(len(tete))]
    th = "".join(f"<th{' class=n' if num[k] else ''}>{inline(c)}</th>" for k, c in enumerate(tete))
    tr = "".join("<tr>" + "".join(f"<td{' class=n' if num[k] else ''}>{inline(c)}</td>" for k, c in enumerate(r)) + "</tr>" for r in corps)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


# ---------------------------------------------------------------- découpage du rapport
def decouper(texte):
    lignes = texte.splitlines()
    titre = lignes[0].lstrip("# ").strip()
    sections, cle = {"intro": []}, "intro"
    for l in lignes[1:]:
        if l.startswith("## "):
            cle = l[3:].strip()
            sections[cle] = []
        else:
            sections[cle].append(l)
    return titre, sections


def gravite(t):
    return next(g for g in GRAVITES if t.lower().startswith(g))


def lire(texte):
    titre, s = decouper(texte)
    bilan = s["Bilan"]
    k = next(i for i, l in enumerate(bilan) if l.startswith("### Propositions"))
    tl = [l for l in bilan[k + 1:] if l.startswith("|")]
    props = []
    for r in map(cellules, tl[2:]):
        props.append({"p": int(r[0]), "texte": r[1], "inc": [int(x) for x in re.findall(r"\d+", r[2])],
                      "effort": r[3], "change": r[4]})
    apres = [l for l in bilan[k + 1:] if not l.startswith("|")]
    synth = {}
    for r in map(cellules, [l for l in s["Synthèse"] if l.startswith("|")][2:]):
        synth[int(r[0])] = {"cas_txt": r[1], "grav_txt": r[2], "g": gravite(r[2]), "resume": r[3], "statut": r[4]}
    cas, incidents = [], {}
    for cle, lignes in s.items():
        m = re.match(r"Cas (\d+) : (.*)", cle)
        if not m:
            continue
        n = int(m.group(1))
        morceaux, courant = {"intro": []}, "intro"
        for l in lignes:
            mi = re.match(r"### Incident (\d+) — (.*)", l)
            if mi:
                courant = int(mi.group(1))
                morceaux[courant] = []
                titre_inc = re.sub(r"\s*\([^()]*(\([^()]*\)[^()]*)*\)\s*$", "", mi.group(2))
                incidents[courant] = {"n": courant, "titre": titre_inc, "cas": n, **synth[courant]}
            else:
                morceaux[courant].append(l)
        for i, corps in morceaux.items():
            if i != "intro":
                incidents[i]["html"] = blocs(corps)
        cas.append({"n": n, "titre": m.group(2), "html": blocs(morceaux["intro"]),
                    "inc": [i for i in morceaux if i != "intro"],
                    "court": next((v["cas_txt"].split(",")[0] for i, v in synth.items() if i in morceaux), m.group(2))})
    return titre, blocs(s["intro"]), blocs(bilan[:k]), blocs(apres), props, cas, incidents


# ---------------------------------------------------------------- page
def figures(liste, perdue=None):
    out = "".join(f'<figure><a href="figures/{f}"><img src="figures/{f}" alt="{html.escape(c)}" loading="lazy"></a>'
                  f"<figcaption>{inline(c)}</figcaption></figure>" for f, c in liste)
    if perdue:
        out += f'<p class="perdue">{perdue}</p>'
    return f'<div class="figs">{out}</div>' if out else ""


def puce(i, inc, court=False):
    t = inc["titre"]
    return (f'<a class="puce g-{inc["g"]}" href="#incident-{i}" title="{html.escape(t)}">'
            f'<b>{i}</b>{"" if court else " " + html.escape(t)}</a>')


def page(titre, intro, bilan, apres, props, cas, incidents):
    n_g = {g: sum(1 for v in incidents.values() if v["g"] == g) for g in GRAVITES}
    par_inc = {}
    for p in props:
        for i in p["inc"]:
            par_inc.setdefault(i, []).append(p["p"])

    carte = "".join(
        f'<div class="ligne"><a class="nom" href="#cas-{c["n"]}"><b>{c["n"]}</b> {html.escape(c["court"])}</a>'
        f'<div class="puces">{"".join(puce(i, incidents[i], True) for i in c["inc"])}</div></div>' for c in cas)
    chiffres = "".join(f'<div><span class="v">{v}</span><span class="l">{l}</span></div>' for v, l in (
        (len(cas), "cas de la littérature"), (len(incidents), "incidents ouverts"),
        (n_g["bloquant"], "bloquants" if n_g["bloquant"] > 1 else "bloquant"), (n_g["bug"], "bugs" if n_g["bug"] > 1 else "bug"), (len(props), "propositions")))
    legende = "".join(f'<span class="puce g-{g}"><b>{n_g[g]}</b> {g}</span>' for g in GRAVITES)

    lp = "".join(
        f'<tr id="proposition-{p["p"]}"><td class="n">{p["p"]}</td><td>{inline(p["texte"])}</td>'
        f'<td><div class="puces">{"".join(puce(i, incidents[i], True) for i in p["inc"])}</div></td>'
        f'<td>{inline(p["effort"])}</td><td>{inline(p["change"])}</td></tr>' for p in props)

    filtres = ('<div class="filtres" role="group" aria-label="Filtrer par gravité">'
               + "".join(f'<button type="button" class="f g-{g}" data-g="{g}" aria-pressed="true">{g} <b>{n_g[g]}</b></button>' for g in GRAVITES)
               + '</div><div class="filtres"><label for="fcas">Cas</label><select id="fcas"><option value="">tous</option>'
               + "".join(f'<option value="{c["n"]}">{c["n"]}. {html.escape(c["court"])}</option>' for c in cas)
               + '</select><button type="button" id="tout">Tout déplier</button><span id="compte"></span></div>')

    li = []
    for i in sorted(incidents):
        v = incidents[i]
        liens = (f'<p class="meta">Cas <a class="ref" href="#cas-{v["cas"]}">{v["cas"]}</a> · gravité : {html.escape(v["grav_txt"])}'
                 f' · statut : {html.escape(v["statut"])}'
                 + (" · proposition " + ", ".join(f'<a class="ref" href="#proposition-{p}">{p}</a>' for p in par_inc[i]) if i in par_inc else "")
                 + "</p>")
        perdue = "La figure de cet incident n'a pas été conservée (pas régénérée)." if i in FIG_PERDUE["incident"] else None
        li.append(f'<details id="incident-{i}" data-g="{v["g"]}" data-cas="{v["cas"]}"><summary>'
                  f'<span class="puce g-{v["g"]}"><b>{i}</b> {v["g"]}</span> <span class="t">{html.escape(v["titre"])}</span></summary>'
                  f'<div class="corps">{liens}{v["html"]}{figures(FIG_INCIDENT.get(i, []), perdue)}</div></details>')

    lc = []
    for c in cas:
        perdue = (f"Les figures du cas « {FIG_PERDUE['cas'][c['n']]} » n'ont pas été conservées (pas régénérées)."
                  if c["n"] in FIG_PERDUE["cas"] else None)
        lc.append(f'<section id="cas-{c["n"]}" class="cas"><h3>Cas {c["n"]} : {inline(c["titre"])}</h3>'
                  f'<div class="puces">{"".join(puce(i, incidents[i]) for i in c["inc"])}</div>'
                  f'{c["html"]}{figures(FIG_CAS.get(c["n"], []), perdue)}</section>')

    out = MODELE
    for cle, val in dict(titre=html.escape(titre), intro=intro, bilan=bilan, apres=apres, carte=carte,
                         chiffres=chiffres, legende=legende, props=lp, filtres=filtres,
                         incidents="".join(li), cas="".join(lc),
                         nprops=str(len(props)), ninc=str(len(incidents)), ncas=str(len(cas))).items():
        out = out.replace(f"@@{cle}@@", val)
    return out


MODELE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport cas littérature</title>
<meta name="claude:search" content="Rapport d'incidents interactif : sept cas publiés d'ES-MDA passés dans l'outil esmda, avec ses incidents classés par gravité et ses propositions de correction. On clique sur un incident, une proposition ou un cas pour naviguer, on filtre par gravité ou par cas. Mise en page de carte d'état-major : bandeau bleu, pastilles colorées, figures des essais.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;800&display=swap" rel="stylesheet">
<style>
/* VOICE  travail : rapport d'essais, dense et posé
   IDEA   une carte de relevé : chaque cas est une ligne de terrain, chaque incident un repère coloré
   PICTURE le tableau de relevé en tête : 7 cas, leurs incidents en pastilles cliquables par gravité
   COLOUR mer #bfe3ee en bandeau, terre #fbfbf2, encre #13242e, magenta pour le bloquant, brun pour le bug
   TYPE   Overpass 800 pour les titres, Overpass pour le texte
   LAYOUT titre et chiffres en haut, relevé pleine largeur dessous ; sous 600px tout s'empile */
:root{color-scheme:light dark;--bg:light-dark(#fbfbf2,#0d1c24);--ink:light-dark(#13242e,#e3edf1);--sea:light-dark(#bfe3ee,#123545);--mute:light-dark(#4d5f68,#9fb2bb);--rule:light-dark(#d9dccd,#25404d);--card:light-dark(#ffffff,#112631);--bloquant:#d6127e;--bug:light-dark(#a8551b,#e08a4c);--friction:light-dark(#22708a,#5fb6d3);--detail:light-dark(#6f7f87,#8d9da5)}
:root[data-theme=light]{color-scheme:light}
:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Overpass,system-ui,sans-serif;overflow-x:clip}
.band{padding-block:clamp(24px,4vw,56px);padding-inline:max(5vw,16px)}
.in{max-width:1240px;margin-inline:auto}
.mer{background:var(--sea)}
h1,h2,h3{font-weight:800;line-height:1.08;letter-spacing:-.02em;text-wrap:balance;margin:0 0 .5em}
h1{font-size:clamp(30px,4.6vw,50px);max-width:22ch}
h2{font-size:clamp(24px,3vw,32px);margin-top:.2em}
h3{font-size:20px;margin-top:0}
p,li{max-width:72ch}
.sous{color:var(--mute);margin:0 0 20px}
.chiffres{display:grid;grid-template-columns:repeat(auto-fit,minmax(8.5em,1fr));gap:4px 20px;margin:0 0 24px}
.chiffres .v{display:block;font-size:clamp(28px,3.4vw,40px);font-weight:800;line-height:1}
.chiffres .l{font-size:14px;color:var(--mute)}
.releve{background:var(--card);border:1px solid var(--rule);border-radius:6px}
.ligne{display:grid;grid-template-columns:minmax(9em,15em) minmax(0,1fr);gap:8px 16px;align-items:center;padding:10px 14px;border-top:1px solid var(--rule)}
.ligne:first-child{border-top:0}
.nom{color:var(--ink);text-decoration:none;font-weight:600}
.nom b{display:inline-block;width:1.4em;color:var(--mute)}
.nom:hover{text-decoration:underline}
.legende{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;font-size:14px}
.puces{display:flex;flex-wrap:wrap;gap:6px}
.puce{display:inline-flex;align-items:center;gap:6px;min-height:32px;padding:3px 10px;border-radius:16px;font-size:14px;text-decoration:none;color:#fff;background:var(--c);border:2px solid var(--c);line-height:1.2}
.puce b{font-variant-numeric:tabular-nums}
a.puce:hover,a.puce:focus-visible{background:var(--card);color:var(--ink)}
.g-bloquant{--c:var(--bloquant)}
.g-bug{--c:var(--bug)}
.g-friction{--c:var(--friction)}
.g-détail{--c:var(--detail)}
nav{background:var(--ink);padding-inline:max(5vw,16px)}
nav .in{display:flex;gap:4px;overflow-x:auto}
nav a{flex:none;color:var(--bg);text-decoration:none;padding:12px 14px;font-weight:600}
nav a:hover,nav a:focus-visible{text-decoration:underline}
@media(min-width:900px){nav{position:sticky;top:0;z-index:2}}
a{color:var(--friction)}
a.ref{font-weight:600}
code{font-size:.92em;background:color-mix(in srgb,var(--sea) 55%,transparent);padding:0 .25em;border-radius:3px;overflow-wrap:anywhere}
.scroll{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;font-size:15px}
th,td{text-align:left;vertical-align:top;padding:7px 10px;border-bottom:1px solid var(--rule)}
th{font-weight:600;border-bottom:2px solid var(--ink)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
#props table{width:100%}
#props tr:target{background:color-mix(in srgb,var(--sea) 60%,transparent)}
.filtres{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 10px}
button,select{font:inherit;font-size:16px;min-height:44px;padding:6px 14px;border-radius:22px;border:2px solid var(--rule);background:var(--card);color:var(--ink);cursor:pointer}
button.f{border-color:var(--c)}
button.f[aria-pressed=true]{background:var(--c);color:#fff}
button:focus-visible,select:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid var(--bloquant);outline-offset:2px}
#compte{color:var(--mute);font-size:14px}
details{background:var(--card);border:1px solid var(--rule);border-radius:6px;margin:8px 0}
details[hidden]{display:none}
summary{display:flex;gap:10px;align-items:center;padding:10px 14px;cursor:pointer;list-style:none;min-height:52px}
summary::-webkit-details-marker{display:none}
summary .t{font-weight:600}
summary::after{content:"+";margin-left:auto;font-weight:800;font-size:20px;color:var(--mute)}
details[open] summary::after{content:"−"}
details:target{box-shadow:0 0 0 3px var(--bloquant)}
.corps{padding:0 18px 14px;border-top:1px solid var(--rule)}
.meta{color:var(--mute);font-size:14px}
.cas{border-top:2px solid var(--ink);padding-top:22px;margin-top:30px}
.cas>.puces{margin-bottom:12px}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px;margin:16px 0}
figure{margin:0}
figure img{display:block;max-width:100%;height:auto;background:#fff;border:1px solid var(--rule);border-radius:4px}
figcaption{font-size:14px;color:var(--mute);margin-top:6px}
.perdue{font-size:14px;color:var(--mute);font-style:italic;margin:0}
@media(max-width:600px){.ligne{grid-template-columns:minmax(0,1fr)}table{font-size:13px}th,td{padding:6px 4px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px;border-bottom:1px solid var(--rule)}.stack td{display:flex;justify-content:space-between;gap:12px;border:0;text-align:right}.stack td::before{content:attr(data-l);color:var(--mute);text-align:left}}
@media(prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
</style>
</head>
<body>
<header class="band mer"><div class="in">
<h1>Le calcul d'esmda est juste ; c'est l'usage qui coince</h1>
<p class="sous">@@titre@@ · branche cas-litterature</p>
<div class="chiffres">@@chiffres@@</div>
<div class="releve">@@carte@@</div>
<div class="legende">@@legende@@</div>
</div></header>
<nav aria-label="Sections"><div class="in"><a href="#bilan">Bilan</a><a href="#propositions">Propositions</a><a href="#incidents">Incidents</a><a href="#les-cas">Cas</a></div></nav>
<main>
<section class="band" id="bilan"><div class="in"><h2>Bilan</h2>@@bilan@@@@intro@@</div></section>
<section class="band" id="propositions"><div class="in"><h2>@@nprops@@ propositions, par priorité</h2>
<div class="scroll" id="props"><table class="stack"><thead><tr><th class="n">#</th><th>Proposition</th><th>Incidents</th><th>Effort estimé</th><th>Change les résultats de l'exemple ?</th></tr></thead><tbody>@@props@@</tbody></table></div>
@@apres@@</div></section>
<section class="band" id="incidents"><div class="in"><h2>@@ninc@@ incidents ouverts</h2>@@filtres@@<div id="liste">@@incidents@@</div></div></section>
<section class="band" id="les-cas"><div class="in"><h2>Les @@ncas@@ cas</h2>@@cas@@</div></section>
</main>
<script>
new MutationObserver(()=>{for(const c of document.querySelectorAll('.stack td:not([data-l])')){let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}).observe(document,{childList:true,subtree:true});
{
const fiches=[...document.querySelectorAll('#liste details')];
const boutons=[...document.querySelectorAll('button.f')];
const sel=document.getElementById('fcas');
const compte=document.getElementById('compte');
const tout=document.getElementById('tout');
const appliquer=()=>{
  const g=new Set(boutons.filter(b=>b.getAttribute('aria-pressed')==='true').map(b=>b.dataset.g));
  let n=0;
  for(const d of fiches){const ok=g.has(d.dataset.g)&&(!sel.value||d.dataset.cas===sel.value);d.hidden=!ok;if(ok)n++}
  compte.textContent=n+' sur '+fiches.length+' affichés';
};
for(const b of boutons)b.addEventListener('click',()=>{b.setAttribute('aria-pressed',b.getAttribute('aria-pressed')==='true'?'false':'true');appliquer()});
sel.addEventListener('change',appliquer);
tout.addEventListener('click',()=>{const ouvrir=fiches.some(d=>!d.open);for(const d of fiches)d.open=ouvrir;tout.textContent=ouvrir?'Tout replier':'Tout déplier'});
const suivre=()=>{
  const id=location.hash.slice(1);
  const d=id&&document.getElementById(id);
  if(d&&d.tagName==='DETAILS'){
    if(d.hidden){for(const b of boutons)b.setAttribute('aria-pressed','true');sel.value='';appliquer()}
    d.open=true;d.scrollIntoView();
  }
};
window.addEventListener('hashchange',suivre);
appliquer();suivre();
}
</script>
</body>
</html>
"""


def main():
    CIBLE.write_text(page(*lire(SOURCE.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"écrit : {CIBLE}")


if __name__ == "__main__":
    main()
