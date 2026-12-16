"""Non-régression de bout en bout : l'exemple complet, comparé à une référence enregistrée.

L'exemple (1000 membres, 4 itérations, graine fixée) est relancé de zéro, puis comparé à
tests/reference/exemple.npz. Le code de calcul est simulateur_jouet.py, celui de
exemple/calcul.yaml, qui calcule tous les membres d'un coup (~10 s) : la chaîne type un
calcul par membre (thermo1d, ~4 min ici) donne les mêmes nombres au bit près, ce que vérifie test_exemple.py
(test_member_chain_equals_the_vectorized_simulator_bit_for_bit). Suivis :
  - écart aux mesures de chaque série, à chaque itération (prior … posterior) ;
  - posterior de chaque paramètre : médiane et bande à 95 %, point par point ;
  - données prédites du posterior : moyenne et écart-type, mesure par mesure.

Tolérance relative 1e-6 : les résultats sont reproductibles, seuls les arrondis peuvent
différer d'une machine (ou d'une bibliothèque d'algèbre linéaire) à l'autre.

Si un changement modifie les résultats VOLONTAIREMENT, régénérez la référence et
committez-la avec le changement, en expliquant pourquoi dans le message de commit :

    python tests/test_non_regression.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import commandes, copie_exemple                   # noqa: E402

from esmda.cli import main                                     # noqa: E402
from esmda.config import load_config                           # noqa: E402
from esmda.workflow import iteration_dir                       # noqa: E402

REFERENCE = Path(__file__).resolve().parent / "reference" / "exemple.npz"
RTOL = 1e-6
REF = dict(np.load(REFERENCE)) if REFERENCE.exists() else {}


def summary(tmp_path):
    """Relance l'exemple complet dans tmp_path et en extrait les grandeurs suivies."""
    path = copie_exemple(tmp_path, membres=1000, iterations=4)
    commandes(path, 'python3 simulateur_jouet.py "$DOSSIER"')
    assert main(["run", str(path)]) == 0
    cfg = load_config(path)
    root, na, obs = cfg["esmda"]["dossier"], cfg["esmda"]["iterations"], cfg["sorties"]
    out = {}
    for k in range(na + 1):
        for name, v in obs.misfit(np.load(iteration_dir(root, k) / "d.npy")).items():
            out[f"ecart/{k}/{name}"] = np.array(v)
    with np.load(iteration_dir(root, na) / "parametres.npz") as post:
        for p in cfg["prior"].params:
            out[f"posterior/{p.name}"] = np.percentile(post[p.name], [2.5, 50, 97.5], axis=0)
    d = np.load(iteration_dir(root, na) / "d.npy")
    out["posterior/d_moyenne"], out["posterior/d_ecart_type"] = d.mean(0), d.std(0)
    return out


@pytest.fixture(scope="module")
def nouveau(tmp_path_factory):
    """L'exemple complet, relancé une fois pour toutes les grandeurs comparées."""
    return summary(tmp_path_factory.mktemp("non_regression"))


def test_tracked_quantities_unchanged(nouveau):
    assert sorted(nouveau) == sorted(REF), "grandeurs suivies différentes : régénérer la référence ?"


@pytest.mark.parametrize("grandeur", sorted(REF))
def test_example_result_matches_the_stored_reference(nouveau, grandeur):
    np.testing.assert_allclose(nouveau[grandeur], REF[grandeur], rtol=RTOL)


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
                err = np.max(np.abs(new[key] - ref[key]) / np.maximum(np.abs(ref[key]), 1e-300))
                print(f"  {key} : écart relatif max {err:.2e}")
    REFERENCE.parent.mkdir(exist_ok=True)
    np.savez_compressed(REFERENCE, **new)
    print(f"Référence écrite : {REFERENCE}")
