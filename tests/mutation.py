"""Mutation audit: injects small bugs, one at a time, and checks a test fails.

To run on the developer's request (about twenty minutes on 8 cores), not
with every test run.

    python tests/mutation.py . [--cibles esmda/core.py ...]
        [--travailleurs 8] [--sortie mutation.jsonl]

Result: one JSON line per mutant (fichier, ligne, mutation, statut: tué,
survit, non couvert). A surviving mutant is a missing test, or a change
without effect on what esmda promises (equivalent mutant): to justify.

Designed to be fast on a PC:
  1. once: coverage per test (which test runs which line) and duration of
     each test;
  2. each mutant runs ONLY the tests that run its line, fastest first,
     stopping at the first failure (-x): a killed mutant costs a fraction
     of a second;
  3. one repository copy per worker, in memory (/dev/shm): no disk write,
     no conflict between workers; one worker per core, numpy on one
     thread;
  4. a line never run by a test: mutant « non couvert », nothing run;
  5. timeout per mutant: 3 × the normal duration of its tests + 10 s
     (infinite loop = killed);
  6. lines that only set the look of a figure: excluded (no test reads a
     figure).
Limit: a line run only in a subprocess started by a test (python -m esmda,
scripts of the example) is not attributed to that test: « non couvert »
for esmda, test files of the example and of the adapter for their scripts.
"""

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

PY = sys.executable
BASE_ENV = dict(
    os.environ,
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    MPLBACKEND="agg",
    PYTHONDONTWRITEBYTECODE="1",
)

# Scripts run as subprocesses by the tests: coverage sees them, without
# saying which test.
SUBPROCESSES = [
    ("exemple_cdl/", "tests/test_exemple_cdl.py"),
    ("exemple/", "tests/test_exemple.py"),
    ("exemple/", "tests/test_non_regression.py"),
]

# Lines that only set the look of a figure (sizes, colours, lines,
# legends): excluded, no test reads a figure.
FIGURE = re.compile(
    r"\b(ax|axs|fig|plt)\.|figsize|fontsize|\blw=|\bms=|\bbins\b"
    r"|_errorbar\(|\bpad\b|ylim"
)

# ---------------- mutations ----------------

CMP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}
BIN = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Div,
    ast.Pow: ast.Mult,
    ast.Mod: ast.Mult,
    ast.MatMult: ast.Mult,
}
BOOL = {ast.And: ast.Or, ast.Or: ast.And}


def _docstrings(tree):
    out = set()
    kinds = (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)
    for n in ast.walk(tree):
        if isinstance(n, kinds) and n.body:
            b = n.body[0]
            if (
                isinstance(b, ast.Expr)
                and isinstance(b.value, ast.Constant)
                and isinstance(b.value.value, str)
            ):
                out.add(id(b.value))
    return out


def _fstring_parts(tree):
    return {
        id(v)
        for n in ast.walk(tree)
        if isinstance(n, ast.JoinedStr)
        for v in ast.walk(n)
    }


def candidates(tree):
    """Return the possible mutations of a tree.

    Returns:
        [(index of the node in ast.walk, description, function that
        mutates the node, or "unwrap")].
    """
    skip = _docstrings(tree) | _fstring_parts(tree)
    out = []
    for i, n in enumerate(ast.walk(tree)):
        if id(n) in skip:
            continue
        if isinstance(n, ast.Compare):
            for j, op in enumerate(n.ops):
                if type(op) in CMP:
                    out.append(
                        (
                            i,
                            f"{type(op).__name__} -> "
                            f"{CMP[type(op)].__name__}",
                            lambda n, j=j: n.ops.__setitem__(
                                j, CMP[type(n.ops[j])]()
                            ),
                        )
                    )
        elif isinstance(n, (ast.BinOp, ast.AugAssign)) and type(n.op) in BIN:
            out.append(
                (
                    i,
                    f"{type(n.op).__name__} -> {BIN[type(n.op)].__name__}",
                    lambda n: setattr(n, "op", BIN[type(n.op)]()),
                )
            )
        elif isinstance(n, ast.BoolOp):
            out.append(
                (
                    i,
                    f"{type(n.op).__name__} -> {BOOL[type(n.op)].__name__}",
                    lambda n: setattr(n, "op", BOOL[type(n.op)]()),
                )
            )
        elif isinstance(n, ast.UnaryOp) and isinstance(
            n.op, (ast.Not, ast.USub)
        ):
            out.append((i, f"remove {type(n.op).__name__}", "unwrap"))
        elif (
            isinstance(n, ast.Constant)
            and type(n.value) in (int, float)
            and not isinstance(n.value, bool)
        ):
            if n.value == 0:
                new = 1
            elif n.value == 1:
                new = 0
            else:
                new = n.value + 1
            out.append(
                (
                    i,
                    f"{n.value!r} -> {new!r}",
                    lambda n, new=new: setattr(n, "value", new),
                )
            )
        elif isinstance(n, ast.Constant) and isinstance(n.value, bool):
            out.append(
                (
                    i,
                    f"{n.value} -> {not n.value}",
                    lambda n: setattr(n, "value", not n.value),
                )
            )
    return out


def mutate(source, index, action):
    """Return the mutated source.

    ast.unparse: comments lost, behaviour identical apart from the mutation.
    """
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    node = nodes[index]
    if action == "unwrap":  # not x -> x; -x -> x
        for parent in nodes:
            for field, value in ast.iter_fields(parent):
                if value is node:
                    setattr(parent, field, node.operand)
                elif isinstance(value, list) and node in value:
                    value[value.index(node)] = node.operand
    else:
        action(node)
    return ast.unparse(ast.fix_missing_locations(tree))


def mutants(repo, targets):
    """Return every mutant of the target files, as dicts."""
    out = []
    for target in targets:
        source = (repo / target).read_text(encoding="utf-8")
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        for index, desc, action in candidates(tree):
            line = getattr(nodes[index], "lineno", None)
            code = source.splitlines()[line - 1].strip() if line else ""
            out.append(
                {
                    "fichier": target,
                    "ligne": line,
                    "index": index,
                    "desc": desc,
                    "code": code,
                    "_action": action,
                }
            )
    return out


# ---------------- map of the tests ----------------


def test_map(repo, scratch):
    """Map lines to tests, by coverage with contexts.

    Returns:
        ({(file, line): [tests]}, {test: duration}).
    """
    env = dict(BASE_ENV, COVERAGE_FILE=str(scratch / ".coverage"))
    subprocess.run(
        [
            PY,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--cov",
            "--cov-context=test",
            "--cov-report=",
            f"--junitxml={scratch / 'durees.xml'}",
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            PY,
            "-m",
            "coverage",
            "json",
            "--show-contexts",
            "-q",
            "-o",
            str(scratch / "cov.json"),
        ],
        cwd=repo,
        env=env,
        check=True,
    )
    lines = {}
    with open(scratch / "cov.json") as f:
        files = json.load(f)["files"]
    for f, v in files.items():
        for line, ctx in v.get("contexts", {}).items():
            tests = sorted({c.split("|")[0] for c in ctx if c})
            lines[(f, int(line))] = tests
    durations = {}
    for tc in ET.parse(scratch / "durees.xml").iter("testcase"):
        cls = tc.get("classname").replace(".", "/") + ".py"
        durations[f"{cls}::{tc.get('name')}"] = float(tc.get("time"))
    return lines, durations


# ---------------- running ----------------


def _init_worker(spaces):
    global SPACE
    SPACE = spaces.get()


def _run_mutant(m):
    repo = SPACE
    target = repo / m["fichier"]
    original = target.read_text(encoding="utf-8")
    target.write_text(m["source"], encoding="utf-8")
    start = time.time()
    # Step 1: the tests of the fastest test file (few imports at
    # collection); step 2, only if the mutant survives: all the others.
    first = m["tests"][0].split("::")[0]
    steps = [
        [t for t in m["tests"] if t.startswith(first + "::")],
        [t for t in m["tests"] if not t.startswith(first + "::")],
    ]
    status, killer = "survit", None
    try:
        for tests in (s for s in steps if s):
            r = subprocess.run(
                [
                    PY,
                    "-m",
                    "pytest",
                    "-x",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-n",
                    "0",
                    f"--basetemp={repo / '.tmp'}",
                    *tests,
                ],
                cwd=repo,
                env=dict(BASE_ENV, PYTHONPATH=str(repo)),
                capture_output=True,
                text=True,
                timeout=m["delai"],
            )
            if r.returncode != 0:
                status = {1: "tué"}.get(r.returncode, "erreur")
                killer = next(
                    (
                        ln.split(" ")[1]
                        for ln in r.stdout.splitlines()
                        if ln.startswith("FAILED ")
                    ),
                    None,
                )
                break
    except subprocess.TimeoutExpired:
        status, killer = "tué (délai)", None
    finally:
        target.write_text(original, encoding="utf-8")
    kept = {k: v for k, v in m.items() if k not in ("source", "tests")}
    return kept | {
        "statut": status,
        "tueur": killer,
        "secondes": round(time.time() - start, 2),
        "n_tests": len(m["tests"]),
    }


def _tests_of(m, lines, durations):
    """Return the tests to run for mutant m, fastest first; [] if none."""
    tests = lines.get((m["fichier"], m["ligne"]), [])
    if not tests:
        # Script run as a subprocess: no test context.
        files = [
            f for prefix, f in SUBPROCESSES if m["fichier"].startswith(prefix)
        ]
        # Line run, by a subprocess.
        if (m["fichier"], m["ligne"]) in lines:
            tests = [
                t
                for t in durations
                if any(t.startswith(f + "::") for f in files)
            ]
    if not tests:
        return []
    # The whole test file: a shared setup (scope="module") is attributed by
    # coverage only to the first test that uses it.
    test_files = {t.split("::")[0] for t in tests}
    tests = [t for t in durations if t.split("::")[0] in test_files]
    tests.sort(key=lambda t: durations.get(t, 1.0))
    return tests


def main():
    """Run the mutation audit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("depot")
    ap.add_argument("--cibles", nargs="+", default=None)
    ap.add_argument("--travailleurs", type=int, default=os.cpu_count())
    ap.add_argument("--sortie", default="mutation.jsonl")
    a = ap.parse_args()
    repo = Path(a.depot).resolve()
    targets = a.cibles or sorted(
        str(p.relative_to(repo)) for p in (repo / "esmda").glob("*.py")
    ) + [
        "exemple_cdl/adaptateur/preparer_membre.py",
        "exemple_cdl/adaptateur/collecter.py",
        "exemple_cdl/code_jouet/conduction1d",
        "exemple/adaptateur/preparer_membre.py",
        "exemple/adaptateur/concatener.py",
        "exemple/code_jouet/thermo1d",
        "exemple/simulateur_jouet.py",
        "exemple/generer_donnees.py",
    ]
    root = Path("/dev/shm/esmda_mutation")
    shutil.rmtree(root, ignore_errors=True)
    scratch = root / "carte"
    scratch.mkdir(parents=True)

    t0 = time.time()
    lines, durations = test_map(repo, scratch)
    print(
        f"Carte des tests : {len(durations)} tests, {time.time() - t0:.0f} s"
    )

    everything = mutants(repo, targets)
    to_run, not_covered = [], []
    looks = [m for m in everything if FIGURE.search(m["code"])]
    everything = [m for m in everything if not FIGURE.search(m["code"])]
    for m in everything:
        tests = _tests_of(m, lines, durations)
        if not tests:
            not_covered.append(
                {k: v for k, v in m.items() if k != "_action"}
                | {"statut": "non couvert"}
            )
            continue
        source = (repo / m["fichier"]).read_text(encoding="utf-8")
        m["source"] = mutate(source, m["index"], m["_action"])
        m["tests"] = tests
        m["delai"] = 3 * sum(durations.get(t, 1.0) for t in tests) + 10
        to_run.append(m)
    for m in everything:
        m.pop("_action", None)
    # Longest first: balanced load.
    to_run.sort(key=lambda m: -m["delai"])
    print(
        f"Mutants : {len(everything)} ({len(to_run)} à lancer, "
        f"{len(not_covered)} sur des lignes non couvertes) ; "
        f"{len(looks)} sur l'apparence des figures, exclus"
    )

    import multiprocessing

    spaces = multiprocessing.Manager().Queue()
    ignore = shutil.ignore_patterns(
        ".git",
        ".venv",
        "resultats",
        "__pycache__",
        "*.png",
        ".coverage*",
        ".tmp",
    )
    for i in range(a.travailleurs):
        w = root / f"w{i}"
        shutil.copytree(repo, w, ignore=ignore)
        spaces.put(w)
    check = subprocess.run(
        [PY, "-c", "import esmda; print(esmda.__file__)"],
        cwd=root / "w0",
        env=dict(BASE_ENV, PYTHONPATH=str(root / "w0")),
        capture_output=True,
        text=True,
    )
    assert check.stdout.startswith(str(root / "w0")), (
        f"esmda importé hors de la copie : {check.stdout}"
    )

    t0, n = time.time(), 0
    with (
        open(a.sortie, "w") as out,
        Pool(a.travailleurs, _init_worker, (spaces,)) as pool,
    ):
        for m in not_covered:
            out.write(json.dumps(m, ensure_ascii=False) + "\n")
        for r in pool.imap_unordered(_run_mutant, to_run):
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            n += 1
            if n % 50 == 0:
                print(
                    f"  {n}/{len(to_run)} en {time.time() - t0:.0f} s",
                    flush=True,
                )
    print(
        f"Terminé : {len(to_run)} mutants en {time.time() - t0:.0f} s -> "
        f"{a.sortie}"
    )
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
