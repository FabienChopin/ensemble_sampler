"""Shared test setup: run settings and small inversion cases.

The helpers below build a setup; they check nothing. What a test checks,
and the values its result depends on, are written in the test itself.
"""

import os  # noqa: I001

# Before numpy: one compute thread per process. The tests already run on all
# the cores (pytest-xdist); without this limit, each process would start one
# thread per core.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# Never a window during the tests, whatever their order: matplotlib in file
# mode.
os.environ["MPLBACKEND"] = "agg"

import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exemple"))


def make_case(
    tmp_path,
    parameters,
    outputs,
    model,
    members=10,
    iterations=2,
    files=None,
    abscissas="",
    seed=1,
):
    """Write a small complete case in tmp_path/cas.

    config.yaml, side files, and a simulation code « modele.py » whose last
    line is `model` (p = parametres.npz, d = folder).

    Args:
        tmp_path: pytest's temporary folder.
        parameters: YAML text of the parametres section, indented by two
            spaces.
        outputs: YAML text of the sorties section, likewise.
        model: Last line of modele.py.
        members: Ne.
        iterations: Na.
        files: {name: content} written next to the YAML (measurements,
            references).
        abscissas: YAML text of the abscisses section, likewise.
        seed: Seed of the inversion.

    Returns:
        The path of the YAML.
    """
    ex = tmp_path / "cas"
    ex.mkdir(parents=True)
    for name, content in (files or {}).items():
        (ex / name).write_text(content, encoding="utf-8")
    (ex / "config.yaml").write_text(
        (f"abscisses:\n{abscissas}" if abscissas else "")
        + f"parametres:\n{parameters}sorties:\n{outputs}"
        f"esmda: {{membres: {members}, iterations: {iterations}, "
        f"graine: {seed}, dossier: resultats}}\n",
        encoding="utf-8",
    )
    (ex / "modele.py").write_text(
        "import sys\nimport numpy as np\nd = sys.argv[1]\n"
        "p = np.load(d + '/parametres.npz')\n" + model + "\n",
        encoding="utf-8",
    )
    write_calcul(ex / "config.yaml", 'python3 modele.py "$DOSSIER"')
    return ex / "config.yaml"


def write_calcul(config, *lines):
    """Write calcul.yaml next to the inversion YAML."""
    (config.parent / "calcul.yaml").write_text(
        yaml.safe_dump({"commandes": list(lines)}), encoding="utf-8"
    )


def read_arrays(folder):
    """Return all the arrays of the .npy and .npz files of a folder.

    Returns:
        {path[:key]: array}.
    """
    out = {}
    for p in sorted(Path(folder).rglob("*.np[yz]")):
        name = p.relative_to(folder).as_posix()
        if p.suffix == ".npy":
            out[name] = np.load(p)
        else:
            with np.load(p) as f:
                out.update({f"{name}:{k}": f[k] for k in f})
    return out


def copy_example(tmp_path, members, iterations, edit=None, name="exemple"):
    """Copy an example to tmp_path/ex with the given members and iterations.

    Only for the tests of the examples (test_exemple.py,
    test_non_regression.py, test_exemple_cdl.py).

    Args:
        tmp_path: pytest's temporary folder.
        members: Ne.
        iterations: Na.
        edit: Optional function that edits the YAML dict.
        name: Folder of the example, exemple or exemple_cdl.

    Returns:
        The path of the copied config.yaml.
    """
    shutil.copytree(
        ROOT / name,
        tmp_path / "ex",
        ignore=shutil.ignore_patterns("resultats", "*.png"),
    )
    path = tmp_path / "ex" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["esmda"].update(membres=members, iterations=iterations)
    if edit:
        edit(raw)
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path
