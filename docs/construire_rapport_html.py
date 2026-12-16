"""Build docs/rapport_cas_litterature.html from the Markdown report.

    python docs/construire_rapport_html.py

Standard library only. The Markdown is the single source: edit the .md,
then run again. The page reads its figures from docs/figures/ (relative
paths); its layout, style and script are in docs/rapport_modele.html.
"""

import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "rapport_cas_litterature.md"
TEMPLATE = HERE / "rapport_modele.html"
TARGET = HERE / "rapport_cas_litterature.html"

# Figures kept (copied from the result folders): (file, caption).
CASE_FIGURES = {
    1: [
        (
            "evensen_non_lineaire_parametres.png",
            "Cas non linéaire : prior N(1, 1) (gris) et posterior d'esmda "
            "(bleu), Ne = 2000.",
        )
    ],
    4: [
        (
            "geertsma_parametres.png",
            "Les 5 paramètres, prior uniforme (gris) et posterior (bleu), "
            "100 membres : la profondeur et le rayon sont contraints, cm et "
            "nu beaucoup moins.",
        )
    ],
    5: [
        (
            "reservoir_2d_sorties.png",
            "Pression au puits : prior (gris), posterior (bleu) et 11 "
            "mesures. L'ajustement est bon…",
        ),
        (
            "reservoir_2d_parametres.png",
            "… mais le champ, tracé comme une « courbe » sur le numéro de "
            "cellule (750 points), ne se lit pas : la vérité (tirets) "
            "zigzague d'une ligne de la grille à l'autre.",
        ),
    ],
}
INCIDENT_FIGURES = {
    2: [
        (
            "geertsma_check.png",
            "Figure de esmda check : à droite, les 441 mesures d'une grille "
            "2D dépliées par numéro de point, en dents de scie.",
        ),
        (
            "geertsma_sorties.png",
            "Figure des sorties : même dépliage ; les « courbes » prior et "
            "posterior relient des points sans voisinage physique.",
        ),
    ],
    3: [
        (
            "reservoir_2d_comparaison.png",
            "À gauche : corrélation avec la cellule (15, 12) dans le prior "
            "de l'exemple (une tache) et dans le prior esmda (une bande "
            "horizontale). À droite : moyenne posterior de dageo et "
            "d'esmda ; celle d'esmda est rayée.",
        ),
        (
            "reservoir_2d_check.png",
            "Figure de esmda check : le champ 2D vu comme une courbe de 750 "
            "points.",
        ),
    ],
    5: [
        (
            "regression_check.png",
            "Figure de esmda check : 25 coefficients indépendants reliés "
            "comme une courbe, et les 100 observations placées sur leur "
            "numéro.",
        )
    ],
}
LOST_FIGURES = {
    "case": {2: "polynôme", 3: "oscillateur", 7: "Theis"},
    "incident": set(),
}
SEVERITIES = ("bloquant", "bug", "friction", "détail")


# ------------------------------------------- Markdown -> HTML (a subset)
def _link_incidents(m):
    """Link each number of « incidents 2, 3 et 5 » to its incident."""
    numbers = re.sub(
        r"\d+",
        lambda n: (
            f'<a class="ref" href="#incident-{n.group(0)}">{n.group(0)}</a>'
        ),
        m.group(2),
    )
    return m.group(1) + " " + numbers


def inline(text):
    """Convert inline Markdown (code, bold, italics, links) to HTML."""
    out = []
    for part in re.split(r"(`[^`]+`)", text):
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
            continue
        p = html.escape(part, quote=False)
        p = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", p)
        p = re.sub(
            r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", p
        )
        p = re.sub(
            r"\bgithub\.com/[\w.-]+/[\w.-]+",
            lambda m: f'<a href="https://{m.group(0)}">{m.group(0)}</a>',
            p,
        )
        p = re.sub(
            r"\b([Ii]ncidents?) (\d+(?:(?:, | et | ou | à )\d+)*)",
            _link_incidents,
            p,
        )
        p = re.sub(
            r"\b([Cc]as) (\d)\b(?! *:)",
            lambda m: (
                f'{m.group(1)} <a class="ref" href="#cas-{m.group(2)}">'
                f"{m.group(2)}</a>"
            ),
            p,
        )
        out.append(p)
    return "".join(out)


ITEM = re.compile(r"^([-*]|\d+\.) (.*)$")


def _convert_list(lines, i):
    """Convert the list starting at lines[i]; return (html, next index)."""
    ordered = lines[i][0].isdigit()
    items = []
    while (
        i < len(lines)
        and (m := ITEM.match(lines[i]))
        and m.group(1)[0].isdigit() == ordered
    ):
        body, i = [m.group(2)], i + 1
        while i < len(lines) and (
            not lines[i].strip() or lines[i].startswith("  ")
        ):
            body.append(lines[i])
            i += 1
        while body and not body[-1].strip():
            body.pop()
        rest = [b for b in body[1:] if b.strip()]
        indent = min((len(b) - len(b.lstrip()) for b in rest), default=0)
        body = [body[0]] + [b[indent:] for b in body[1:]]
        content = convert_blocks(body)
        if content.count("<p>") == 1 and content.startswith("<p>"):
            content = content[3:].replace("</p>", "", 1)
        items.append(f"<li>{content}</li>")
        while i < len(lines) and not lines[i].strip():
            i += 1
    tag = "ol" if ordered else "ul"
    return f"<{tag}>{''.join(items)}</{tag}>", i


def convert_blocks(lines):
    """Convert Markdown lines (paragraphs, lists, tables) to HTML."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.strip() == "---":
            i += 1
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out.append(convert_table(lines[i:j]))
            i = j
        elif ITEM.match(line):
            block, i = _convert_list(lines, i)
            out.append(block)
        else:
            j = i
            while (
                j < len(lines)
                and lines[j].strip()
                and not lines[j].startswith("|")
                and not ITEM.match(lines[j])
            ):
                j += 1
            text = " ".join(x.strip() for x in lines[i:j])
            out.append(f"<p>{inline(text)}</p>")
            i = j
    return "".join(out)


def split_cells(line):
    """Return the cells of a Markdown table row."""
    return [c.strip() for c in line.strip().strip("|").split("|")]


def convert_table(lines):
    """Convert a Markdown table; numeric columns are right-aligned."""
    head = split_cells(lines[0])
    rows = [split_cells(line) for line in lines[2:]]
    numeric = [
        all(
            re.fullmatch(r"[−+\-]?[\d\s,.]+(e-?\d+)?|—", r[k])
            for r in rows
            if k < len(r)
        )
        for k in range(len(head))
    ]

    def cls(k):
        return " class=n" if numeric[k] else ""

    th = "".join(
        f"<th{cls(k)}>{inline(c)}</th>" for k, c in enumerate(head)
    )
    tr = "".join(
        "<tr>"
        + "".join(f"<td{cls(k)}>{inline(c)}</td>" for k, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{th}</tr></thead>'
        f"<tbody>{tr}</tbody></table></div>"
    )


# ----------------------------------------------- splitting the report
def split_sections(text):
    """Return the title and the « ## » sections, {heading: lines}."""
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip()
    sections, key = {"intro": []}, "intro"
    for line in lines[1:]:
        if line.startswith("## "):
            key = line[3:].strip()
            sections[key] = []
        else:
            sections[key].append(line)
    return title, sections


def get_severity(text):
    """Return the severity a « Gravité » cell starts with."""
    return next(g for g in SEVERITIES if text.lower().startswith(g))


def _table_rows(lines):
    """Return the cells of the body rows of the table in lines."""
    table = [line for line in lines if line.startswith("|")]
    return [split_cells(line) for line in table[2:]]


def _read_case(n, title, lines, synthesis, incidents):
    """Return the dict of case n; add its incidents to incidents."""
    parts, current = {"intro": []}, "intro"
    for line in lines:
        mi = re.match(r"### Incident (\d+) — (.*)", line)
        if mi:
            current = int(mi.group(1))
            parts[current] = []
            incident_title = re.sub(
                r"\s*\([^()]*(\([^()]*\)[^()]*)*\)\s*$", "", mi.group(2)
            )
            incidents[current] = {
                "n": current,
                "title": incident_title,
                "case": n,
                **synthesis[current],
            }
        else:
            parts[current].append(line)
    for i, body in parts.items():
        if i != "intro":
            incidents[i]["html"] = convert_blocks(body)
    short = next(
        (
            v["case_text"].split(",")[0]
            for i, v in synthesis.items()
            if i in parts
        ),
        title,
    )
    return {
        "n": n,
        "title": title,
        "html": convert_blocks(parts["intro"]),
        "incidents": [i for i in parts if i != "intro"],
        "short": short,
    }


def read_report(text):
    """Read the Markdown report.

    Returns:
        (title, intro html, summary html, html after the proposals,
        proposals, cases, incidents).
    """
    title, s = split_sections(text)
    summary = s["Bilan"]
    k = next(
        i
        for i, line in enumerate(summary)
        if line.startswith("### Propositions")
    )
    proposals = [
        {
            "n": int(r[0]),
            "text": r[1],
            "incidents": [int(x) for x in re.findall(r"\d+", r[2])],
            "effort": r[3],
            "changes": r[4],
        }
        for r in _table_rows(summary[k + 1 :])
    ]
    after = [line for line in summary[k + 1 :] if not line.startswith("|")]
    synthesis = {
        int(r[0]): {
            "case_text": r[1],
            "severity_text": r[2],
            "g": get_severity(r[2]),
            "summary": r[3],
            "status": r[4],
        }
        for r in _table_rows(s["Synthèse"])
    }
    cases, incidents = [], {}
    for key, lines in s.items():
        m = re.match(r"Cas (\d+) : (.*)", key)
        if m:
            cases.append(
                _read_case(
                    int(m.group(1)), m.group(2), lines, synthesis, incidents
                )
            )
    return (
        title,
        convert_blocks(s["intro"]),
        convert_blocks(summary[:k]),
        convert_blocks(after),
        proposals,
        cases,
        incidents,
    )


# --------------------------------------------------------------- page
def figures_html(figures, lost=None):
    """Return the figures block, with the « lost figures » note if any."""
    out = "".join(
        f'<figure><a href="figures/{f}"><img src="figures/{f}" '
        f'alt="{html.escape(c)}" loading="lazy"></a>'
        f"<figcaption>{inline(c)}</figcaption></figure>"
        for f, c in figures
    )
    if lost:
        out += f'<p class="perdue">{lost}</p>'
    return f'<div class="figs">{out}</div>' if out else ""


def badge(i, incident, short=False):
    """Return the coloured badge linking to incident i."""
    t = incident["title"]
    label = "" if short else " " + html.escape(t)
    return (
        f'<a class="puce g-{incident["g"]}" href="#incident-{i}" '
        f'title="{html.escape(t)}"><b>{i}</b>{label}</a>'
    )


def _badges(numbers, incidents, short=True):
    return "".join(badge(i, incidents[i], short) for i in numbers)


def _plural(n, word):
    return word + "s" if n > 1 else word


def _header_html(cases, incidents, proposals, counts):
    """Return the map of cases, the key figures and the legend."""
    map_ = "".join(
        f'<div class="ligne"><a class="nom" href="#cas-{c["n"]}">'
        f'<b>{c["n"]}</b> {html.escape(c["short"])}</a>'
        f'<div class="puces">{_badges(c["incidents"], incidents)}</div></div>'
        for c in cases
    )
    numbers = (
        (len(cases), "cas de la littérature"),
        (len(incidents), "incidents ouverts"),
        (counts["bloquant"], _plural(counts["bloquant"], "bloquant")),
        (counts["bug"], _plural(counts["bug"], "bug")),
        (len(proposals), "propositions"),
    )
    figures = "".join(
        f'<div><span class="v">{v}</span><span class="l">{label}</span></div>'
        for v, label in numbers
    )
    legend = "".join(
        f'<span class="puce g-{g}"><b>{counts[g]}</b> {g}</span>'
        for g in SEVERITIES
    )
    return map_, figures, legend


def _filters_html(cases, counts):
    """Return the severity buttons and the case selector."""
    buttons = "".join(
        f'<button type="button" class="f g-{g}" data-g="{g}" '
        f'aria-pressed="true">{g} <b>{counts[g]}</b></button>'
        for g in SEVERITIES
    )
    options = "".join(
        f'<option value="{c["n"]}">{c["n"]}. {html.escape(c["short"])}'
        f"</option>"
        for c in cases
    )
    return (
        '<div class="filtres" role="group" aria-label="Filtrer par gravité">'
        + buttons
        + '</div><div class="filtres"><label for="fcas">Cas</label>'
        '<select id="fcas"><option value="">tous</option>'
        + options
        + '</select><button type="button" id="tout">Tout déplier</button>'
        '<span id="compte"></span></div>'
    )


def _incident_html(i, v, by_incident):
    """Return the folding block of incident i."""
    proposals = ""
    if i in by_incident:
        proposals = " · proposition " + ", ".join(
            f'<a class="ref" href="#proposition-{p}">{p}</a>'
            for p in by_incident[i]
        )
    meta = (
        f'<p class="meta">Cas <a class="ref" href="#cas-{v["case"]}">'
        f'{v["case"]}</a> · gravité : {html.escape(v["severity_text"])}'
        f' · statut : {html.escape(v["status"])}{proposals}</p>'
    )
    lost = None
    if i in LOST_FIGURES["incident"]:
        lost = (
            "La figure de cet incident n'a pas été conservée "
            "(pas régénérée)."
        )
    figures = figures_html(INCIDENT_FIGURES.get(i, []), lost)
    return (
        f'<details id="incident-{i}" data-g="{v["g"]}" '
        f'data-cas="{v["case"]}"><summary>'
        f'<span class="puce g-{v["g"]}"><b>{i}</b> {v["g"]}</span> '
        f'<span class="t">{html.escape(v["title"])}</span></summary>'
        f'<div class="corps">{meta}{v["html"]}{figures}</div></details>'
    )


def _case_html(c, incidents):
    """Return the section of case c."""
    lost = None
    if c["n"] in LOST_FIGURES["case"]:
        lost = (
            f"Les figures du cas « {LOST_FIGURES['case'][c['n']]} » n'ont "
            f"pas été conservées (pas régénérées)."
        )
    badges = _badges(c["incidents"], incidents, short=False)
    figures = figures_html(CASE_FIGURES.get(c["n"], []), lost)
    return (
        f'<section id="cas-{c["n"]}" class="cas"><h3>Cas {c["n"]} : '
        f'{inline(c["title"])}</h3><div class="puces">{badges}</div>'
        f'{c["html"]}{figures}</section>'
    )


def build_page(title, intro, summary, after, proposals, cases, incidents):
    """Return the HTML page: the template with its @@…@@ filled in."""
    counts = {
        g: sum(1 for v in incidents.values() if v["g"] == g)
        for g in SEVERITIES
    }
    by_incident = {}
    for p in proposals:
        for i in p["incidents"]:
            by_incident.setdefault(i, []).append(p["n"])
    map_, figures, legend = _header_html(cases, incidents, proposals, counts)
    rows = "".join(
        f'<tr id="proposition-{p["n"]}"><td class="n">{p["n"]}</td>'
        f'<td>{inline(p["text"])}</td>'
        f'<td><div class="puces">{_badges(p["incidents"], incidents)}'
        f"</div></td>"
        f'<td>{inline(p["effort"])}</td><td>{inline(p["changes"])}</td></tr>'
        for p in proposals
    )
    values = {
        "title": html.escape(title),
        "intro": intro,
        "summary": summary,
        "after": after,
        "map": map_,
        "figures": figures,
        "legend": legend,
        "props": rows,
        "filters": _filters_html(cases, counts),
        "incidents": "".join(
            _incident_html(i, incidents[i], by_incident)
            for i in sorted(incidents)
        ),
        "cases": "".join(_case_html(c, incidents) for c in cases),
        "nprops": str(len(proposals)),
        "ninc": str(len(incidents)),
        "ncas": str(len(cases)),
    }
    out = TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        out = out.replace(f"@@{key}@@", value)
    return out


def main():
    """Write the HTML page."""
    report = read_report(SOURCE.read_text(encoding="utf-8"))
    TARGET.write_text(build_page(*report), encoding="utf-8")
    print(f"écrit : {TARGET}")


if __name__ == "__main__":
    main()
