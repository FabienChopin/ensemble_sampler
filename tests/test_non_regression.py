"""Non-régression de bout en bout : l'exemple complet, comparé à une référence enregistrée.

L'exemple (1000 membres, 4 itérations, graine fixée) est relancé de zéro, puis comparé à
tests/reference/exemple.npz :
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import make_example                              # noqa: E402

from esmda.config import load_calcul, load_config              # noqa: E402
from esmda.workflow import iteration_dir, run                  # noqa: E402

REFERENCE = Path(__file__).resolve().parent / "reference" / "exemple.npz"
RTOL = 1e-6


def summary(tmp_path):
    """Relance l'exemple complet dans tmp_path et en extrait les grandeurs suivies."""
    path = make_example(tmp_path, membres=1000, iterations=4)
    cfg = load_config(path)
    run(cfg, load_calcul(path.parent / "calcul.yaml"))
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


def test_example_matches_reference(tmp_path):
    ref = dict(np.load(REFERENCE))
    new = summary(tmp_path)
    assert new.keys() == ref.keys(), "grandeurs suivies différentes : régénérer la référence ?"
    for key in ref:
        np.testing.assert_allclose(new[key], ref[key], rtol=RTOL, err_msg=key)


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
