"""Make synthetic measurements for exemple_cdl, with the real chain.

    python generer_donnees.py [--graine 2024]

1. draws ONE "truth" from the prior of config.yaml (fixed parameters
   included, as esmda writes them);
2. computes it as esmda would: adaptateur/calculer_membre.sh (membre.cdl,
   source_term.txt, conduction1d), then the field at the sensors of
   adaptateur/collecter.py;
3. writes, for each series of config.yaml, its values every 2 s with a
   Gaussian noise of standard deviation its sigma, at its « mesures »
   path;
4. writes the truth to mesures/parametres_vrais.npz (for
   `esmda results --verite`).
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # esmda, without installation
sys.path.insert(0, str(HERE / "adaptateur"))

from collecter import read_sensors  # noqa: E402

from esmda.config import _yaml, load_prior  # noqa: E402


def generate(config, seed=2024):
    """Write the synthetic measurements and the truth.

    Args:
        config: The inversion YAML.
        seed: Seed of the random generator.
    """
    config = Path(config)
    prior = load_prior(config)
    rng = np.random.default_rng(seed)
    truth = prior.to_physical(prior.sample_m(1, rng))
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder) / "parametres.npz", **truth)
        subprocess.run(
            ["bash", HERE / "adaptateur" / "calculer_membre.sh", folder, "0"],
            check=True,
        )
        sensors, t = read_sensors(
            Path(folder) / "membres" / "membre_0000" / "champ.csv"
        )
    for name, d in _yaml(config)["sorties"].items():
        keep = (t > 0) & (np.round(t) % 2 == 0)
        values = sensors[name][keep] + rng.normal(0, d["sigma"], keep.sum())
        path = config.parent / d["mesures"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            path,
            np.c_[t[keep], values],
            fmt="%.3f %.4f",
            header=f"temps_s  temperature_K   ({name}, données synthétiques "
            f": conduction1d + bruit sigma = {d['sigma']} K, graine {seed})",
        )
        print(f"  {name:<24s} {keep.sum()} mesures -> {path}")
    out = config.parent / "mesures" / "parametres_vrais.npz"
    np.savez(out, **{p.name: truth[p.name][0] for p in prior.params})
    print(f"  vérité ({len(prior.params)} paramètre(s)) -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Fabrique les mesures synthétiques de exemple_cdl."
    )
    ap.add_argument("--graine", type=int, default=2024)
    generate(HERE / "config.yaml", ap.parse_args().graine)
