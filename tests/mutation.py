"""Audit par mutation : injecte de petits bugs, un à la fois, et vérifie qu'un test échoue.
À lancer sur demande du développeur (une vingtaine de minutes sur 8 cœurs), pas à chaque test.

    python tests/mutation.py . [--cibles esmda/core.py ...] [--travailleurs 8] [--sortie mutation.jsonl]

Résultat : une ligne JSON par mutant (fichier, ligne, mutation, statut : tué, survit, non
couvert). Un mutant qui survit est un test manquant, ou un changement sans effet sur ce
qu'esmda promet (mutant équivalent) : à justifier.

Conçu pour aller vite sur un PC :
  1. une fois : couverture par test (quel test exécute quelle ligne) et durée de chaque test ;
  2. chaque mutant ne lance QUE les tests qui exécutent sa ligne, du plus rapide au plus lent,
     arrêt au premier échec (-x) : un mutant tué coûte une fraction de seconde ;
  3. un dépôt copié par travailleur, en mémoire (/dev/shm) : aucune écriture disque, pas de
     conflit entre travailleurs ; un travailleur par cœur, numpy sur un seul fil ;
  4. une ligne jamais exécutée par un test : mutant « non couvert », sans rien lancer ;
  5. délai par mutant : 3 × la durée normale de ses tests + 10 s (boucle infinie = tué) ;
  6. lignes qui ne règlent que l'apparence d'une figure : exclues (aucun test ne lit une figure).
Limite : une ligne exécutée seulement dans un sous-processus lancé par un test (python -m
esmda, scripts de l'exemple) n'est pas attribuée à ce test : « non couvert » pour esmda,
fichiers de test de l'exemple et de l'adaptateur pour leurs scripts.
"""
import argparse
import ast
import copy
import json
import re
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

PY = sys.executable
ENV_BASE = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                MPLBACKEND="agg", PYTHONDONTWRITEBYTECODE="1")

# scripts lancés en sous-processus par les tests : la couverture les voit, sans dire quel test
SOUS_PROCESSUS = [("adaptateurs/cdl/", "tests/test_adaptateur_cdl.py"),
                  ("exemple/", "tests/test_exemple.py"), ("exemple/", "tests/test_non_regression.py")]

# lignes qui ne règlent que l'apparence d'une figure (tailles, couleurs, traits, légendes) :
# exclues, aucun test ne lit une figure
FIGURE = re.compile(r"\b(ax|axs|fig|plt)\.|figsize|fontsize|\blw=|\bms=|\bbins\b|_errorbar\(|\bpad\b|ylim")

# ---------------- mutations ----------------

CMP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq,
       ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}
BIN = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult, ast.FloorDiv: ast.Div,
       ast.Pow: ast.Mult, ast.Mod: ast.Mult, ast.MatMult: ast.Mult}
BOOL = {ast.And: ast.Or, ast.Or: ast.And}


def _docstrings(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                out.add(id(b.value))
    return out


def _fstring_parts(tree):
    return {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in ast.walk(n)}


def candidates(tree):
    """(index du nœud dans ast.walk, description, fonction qui mute le nœud) pour chaque mutation."""
    skip = _docstrings(tree) | _fstring_parts(tree)
    out = []
    for i, n in enumerate(ast.walk(tree)):
        if id(n) in skip:
            continue
        if isinstance(n, ast.Compare):
            for j, op in enumerate(n.ops):
                if type(op) in CMP:
                    out.append((i, f"{type(op).__name__} -> {CMP[type(op)].__name__}",
                                lambda n, j=j: n.ops.__setitem__(j, CMP[type(n.ops[j])]())))
        elif isinstance(n, (ast.BinOp, ast.AugAssign)) and type(n.op) in BIN:
            out.append((i, f"{type(n.op).__name__} -> {BIN[type(n.op)].__name__}",
                        lambda n: setattr(n, "op", BIN[type(n.op)]())))
        elif isinstance(n, ast.BoolOp):
            out.append((i, f"{type(n.op).__name__} -> {BOOL[type(n.op)].__name__}",
                        lambda n: setattr(n, "op", BOOL[type(n.op)]())))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.Not, ast.USub)):
            out.append((i, f"remove {type(n.op).__name__}", "unwrap"))
        elif isinstance(n, ast.Constant) and type(n.value) in (int, float) and not isinstance(n.value, bool):
            new = 1 if n.value == 0 else (0 if n.value == 1 else n.value + 1)
            out.append((i, f"{n.value!r} -> {new!r}", lambda n, new=new: setattr(n, "value", new)))
        elif isinstance(n, ast.Constant) and isinstance(n.value, bool):
            out.append((i, f"{n.value} -> {not n.value}", lambda n: setattr(n, "value", not n.value)))
    return out


def mutate(source, index, action):
    """Source mutée (ast.unparse : commentaires perdus, comportement identique hors mutation)."""
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    node = nodes[index]
    if action == "unwrap":                                    # not x -> x ; -x -> x
        for parent in nodes:
            for field, value in ast.iter_fields(parent):
                if value is node:
                    setattr(parent, field, node.operand)
                elif isinstance(value, list) and node in value:
                    value[value.index(node)] = node.operand
    else:
        action(node)
    return ast.unparse(ast.fix_missing_locations(tree))


def mutants(repo, cibles):
    out = []
    for cible in cibles:
        source = (repo / cible).read_text(encoding="utf-8")
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        for index, desc, action in candidates(tree):
            line = getattr(nodes[index], "lineno", None)
            out.append({"fichier": cible, "ligne": line, "index": index, "desc": desc,
                        "code": source.splitlines()[line - 1].strip() if line else "", "_action": action})
    return out


# ---------------- carte des tests ----------------

def carte(repo, scratch):
    """{(fichier, ligne): [tests]} par la couverture avec contextes, et {test: durée}."""
    env = dict(ENV_BASE, COVERAGE_FILE=str(scratch / ".coverage"))
    subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--cov", "--cov-context=test",
                    "--cov-report=", f"--junitxml={scratch / 'durees.xml'}"], cwd=repo, env=env,
                   check=True, capture_output=True)
    subprocess.run([PY, "-m", "coverage", "json", "--show-contexts", "-q", "-o", str(scratch / "cov.json")],
                   cwd=repo, env=env, check=True)
    lignes = {}
    for f, v in json.load(open(scratch / "cov.json"))["files"].items():
        for ligne, ctx in v.get("contexts", {}).items():
            tests = sorted({c.split("|")[0] for c in ctx if c})
            lignes[(f, int(ligne))] = tests
    durees = {}
    for tc in ET.parse(scratch / "durees.xml").iter("testcase"):
        cls = tc.get("classname").replace(".", "/") + ".py"
        durees[f"{cls}::{tc.get('name')}"] = float(tc.get("time"))
    return lignes, durees


# ---------------- exécution ----------------

def _travailleur_init(espaces):
    global ESPACE
    ESPACE = espaces.get()


def _un_mutant(m):
    repo = ESPACE
    cible = repo / m["fichier"]
    original = cible.read_text(encoding="utf-8")
    cible.write_text(m["source"], encoding="utf-8")
    debut = time.time()
    # Étape 1 : les tests du fichier de test le plus rapide (peu d'imports à la collecte) ;
    # étape 2, seulement si le mutant survit : tous les autres.
    premier = m["tests"][0].split("::")[0]
    etapes = [[t for t in m["tests"] if t.startswith(premier + "::")],
              [t for t in m["tests"] if not t.startswith(premier + "::")]]
    statut, tueur = "survit", None
    try:
        for tests in (e for e in etapes if e):
            r = subprocess.run([PY, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-n", "0",
                                f"--basetemp={repo / '.tmp'}", *tests],
                               cwd=repo, env=dict(ENV_BASE, PYTHONPATH=str(repo)), capture_output=True, text=True,
                               timeout=m["delai"])
            if r.returncode != 0:
                statut = {1: "tué"}.get(r.returncode, "erreur")
                tueur = next((ln.split(" ")[1] for ln in r.stdout.splitlines() if ln.startswith("FAILED ")), None)
                break
    except subprocess.TimeoutExpired:
        statut, tueur = "tué (délai)", None
    finally:
        cible.write_text(original, encoding="utf-8")
    return {k: v for k, v in m.items() if k not in ("source", "tests")} | {
        "statut": statut, "tueur": tueur, "secondes": round(time.time() - debut, 2), "n_tests": len(m["tests"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("depot")
    ap.add_argument("--cibles", nargs="+", default=None)
    ap.add_argument("--travailleurs", type=int, default=os.cpu_count())
    ap.add_argument("--sortie", default="mutation.jsonl")
    a = ap.parse_args()
    repo = Path(a.depot).resolve()
    cibles = a.cibles or sorted(str(p.relative_to(repo)) for p in (repo / "esmda").glob("*.py")) + [
        "adaptateurs/cdl/preparer_membre.py", "exemple/adaptateur/preparer_membre.py",
        "exemple/adaptateur/concatener.py", "exemple/code_jouet/thermo1d", "exemple/simulateur_jouet.py",
        "exemple/generer_donnees.py"]
    racine = Path("/dev/shm/esmda_mutation")
    shutil.rmtree(racine, ignore_errors=True)
    scratch = racine / "carte"
    scratch.mkdir(parents=True)

    t0 = time.time()
    lignes, durees = carte(repo, scratch)
    print(f"Carte des tests : {len(durees)} tests, {time.time() - t0:.0f} s")

    tous = mutants(repo, cibles)
    a_lancer, non_couverts = [], []
    apparence = [m for m in tous if FIGURE.search(m["code"])]
    tous = [m for m in tous if not FIGURE.search(m["code"])]
    for m in tous:
        tests = lignes.get((m["fichier"], m["ligne"]), [])
        if not tests:                         # script lancé en sous-processus : pas de contexte de test
            fichiers = [f for prefixe, f in SOUS_PROCESSUS if m["fichier"].startswith(prefixe)]
            executee = (m["fichier"], m["ligne"]) in lignes      # ligne exécutée, par un sous-processus
            tests = [t for t in durees if any(t.startswith(f + "::") for f in fichiers)] if executee else []
        if not tests:
            non_couverts.append({k: v for k, v in m.items() if k != "_action"} | {"statut": "non couvert"})
            continue
        # tout le fichier de test : un décor partagé (scope="module") n'est attribué par la
        # couverture qu'au premier test qui l'utilise
        fichiers_tests = {t.split("::")[0] for t in tests}
        tests = [t for t in durees if t.split("::")[0] in fichiers_tests]
        tests.sort(key=lambda t: durees.get(t, 1.0))
        source = (repo / m["fichier"]).read_text(encoding="utf-8")
        m["source"] = mutate(source, m["index"], m["_action"])
        m["tests"], m["delai"] = tests, 3 * sum(durees.get(t, 1.0) for t in tests) + 10
        a_lancer.append(m)
    for m in tous:
        m.pop("_action", None)
    a_lancer.sort(key=lambda m: -m["delai"])                      # les plus longs d'abord : charge équilibrée
    print(f"Mutants : {len(tous)} ({len(a_lancer)} à lancer, {len(non_couverts)} sur des lignes non couvertes) ; "
          f"{len(apparence)} sur l'apparence des figures, exclus")

    import multiprocessing
    espaces = multiprocessing.Manager().Queue()
    ignore = shutil.ignore_patterns(".git", ".venv", "resultats", "__pycache__", "*.png", ".coverage*", ".tmp")
    for i in range(a.travailleurs):
        w = racine / f"w{i}"
        shutil.copytree(repo, w, ignore=ignore)
        espaces.put(w)
    verif = subprocess.run([PY, "-c", "import esmda; print(esmda.__file__)"], cwd=racine / "w0",
                           env=dict(ENV_BASE, PYTHONPATH=str(racine / "w0")), capture_output=True, text=True)
    assert verif.stdout.startswith(str(racine / "w0")), f"esmda importé hors de la copie : {verif.stdout}"

    t0, n = time.time(), 0
    with open(a.sortie, "w") as out, Pool(a.travailleurs, _travailleur_init, (espaces,)) as pool:
        for m in non_couverts:
            out.write(json.dumps(m, ensure_ascii=False) + "\n")
        for r in pool.imap_unordered(_un_mutant, a_lancer):
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            n += 1
            if n % 50 == 0:
                print(f"  {n}/{len(a_lancer)} en {time.time() - t0:.0f} s", flush=True)
    print(f"Terminé : {len(a_lancer)} mutants en {time.time() - t0:.0f} s -> {a.sortie}")
    shutil.rmtree(racine, ignore_errors=True)


if __name__ == "__main__":
    main()
