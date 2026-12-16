"""End-to-end non-regression: the full example, against a stored reference.

The example (1000 members, 4 iterations, fixed seed) is run from scratch,
then compared to tests/reference/exemple.npz. The simulation code is
simulateur_jouet.py, the one in exemple/calcul.yaml, which computes all the
members at once (~10 s): the typical per-member pipeline (thermo1d, ~4 min
here) gives the same numbers bit for bit, as test_exemple.py checks
(test_member_pipeline_equals_the_vectorized_simulator_bit_for_bit). Tracked:

  - misfit to the measurements of each series, at each iteration
    (prior … posterior);
  - posterior of each parameter: median and 95% band, point by point;
  - predicted data of the posterior: mean and std, measurement by
    measurement.

Relative tolerance 1e-6: the results are reproducible, only rounding may
differ from one machine (or linear algebra library) to another.

If a change modifies the results ON PURPOSE, regenerate the reference and
commit it with the change, explaining why in the commit message:

    python tests/test_non_regression.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import copy_example, write_calcul  # noqa: E402

from esmda.cli import main  # noqa: E402
from esmda.config import load_config  # noqa: E402
from esmda.workflow import iteration_dir  # noqa: E402

REFERENCE = Path(__file__).resolve().parent / "reference" / "exemple.npz"
RTOL = 1e-6
REF = dict(np.load(REFERENCE)) if REFERENCE.exists() else {}


def summary(tmp_path):
    """Run the full example in tmp_path and extract the tracked quantities.

    The keys are those stored in the reference file.
    """
    path = copy_example(tmp_path, members=1000, iterations=4)
    write_calcul(path, 'python3 simulateur_jouet.py "$DOSSIER"')
    assert main(["run", str(path)]) == 0
    cfg = load_config(path)
    root, na = cfg["esmda"]["dossier"], cfg["esmda"]["iterations"]
    obs = cfg["sorties"]
    out = {}
    for k in range(na + 1):
        d = np.load(iteration_dir(root, k) / "d.npy")
        for name, v in obs.misfit(d).items():
            out[f"ecart/{k}/{name}"] = np.array(v)
    with np.load(iteration_dir(root, na) / "parametres.npz") as post:
        for p in cfg["prior"].params:
            out[f"posterior/{p.name}"] = np.percentile(
                post[p.name], [2.5, 50, 97.5], axis=0
            )
    d = np.load(iteration_dir(root, na) / "d.npy")
    out["posterior/d_moyenne"] = d.mean(0)
    out["posterior/d_ecart_type"] = d.std(0)
    return out


@pytest.fixture(scope="module")
def new(tmp_path_factory):
    """Return the full example, run once for all the compared quantities."""
    return summary(tmp_path_factory.mktemp("non_regression"))


def test_tracked_quantities_unchanged(new):
    assert sorted(new) == sorted(REF), (
        "tracked quantities differ: regenerate the reference?"
    )


@pytest.mark.parametrize("quantity", sorted(REF))
def test_example_result_matches_the_stored_reference(new, quantity):
    np.testing.assert_allclose(new[quantity], REF[quantity], rtol=RTOL)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        new = summary(Path(tmp))
    if REFERENCE.exists():
        ref = dict(np.load(REFERENCE))
        for key in sorted(set(ref) | set(new)):
            if key not in ref or key not in new:
                print(f"  {key} : {'ajouté' if key in new else 'retiré'}")
            elif new[key].shape != ref[key].shape:
                print(f"  {key} : forme {ref[key].shape} -> {new[key].shape}")
            elif not np.allclose(new[key], ref[key], rtol=RTOL, atol=0):
                err = np.max(
                    np.abs(new[key] - ref[key])
                    / np.maximum(np.abs(ref[key]), 1e-300)
                )
                print(f"  {key} : écart relatif max {err:.2e}")
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE, **new)
    print(f"Référence écrite : {REFERENCE}")
