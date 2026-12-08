"""Écrit les mesures, et le YAML : esmda n'accepte qu'un sigma par série, et chacune des 50
mesures a le sien (max(5, 0,2 |x|)) : il faut 50 séries d'une mesure, donc un YAML généré.
"""
from pathlib import Path

import numpy as np

from oscillateur import mesures

ICI = Path(__file__).resolve().parent

t, v, err = mesures()
for k, (ti, vi) in enumerate(zip(t, v)):
    np.savetxt(ICI / "mesures" / f"x_{k:02d}.txt", [[ti, vi]], fmt="%.12g", header="k  x")
lignes = [
    "# iterative_ensemble_smoother, exemple « anharmonic oscillator » (Asch, Bocquet & Nodet § 6.3.4).",
    "# FICHIER GÉNÉRÉ par generer_mesures.py : une série par mesure (un sigma chacune).",
    "parametres:",
    "  omega:",
    "    loi: uniforme",
    "    bande: {entre: [0.025, 0.045]}      # stats.uniform(loc=0.025, scale=0.02)",
    "  lambda:",
    "    loi: uniforme",
    "    bande: {entre: [0.0002, 0.0004]}    # stats.uniform(loc=0.0002, scale=0.0002)",
    "sorties:",
]
for k, e in enumerate(err):
    lignes += [f"  x_{k:02d}:", f"    mesures: mesures/x_{k:02d}.txt", f"    sigma: {e:.12g}"]
lignes += ["esmda:", "  membres: 100", "  iterations: 4", "  graine: 1", "  dossier: resultats"]
(ICI / "config.yaml").write_text("\n".join(lignes) + "\n", encoding="utf-8")
print(f"{len(t)} mesures, sigma de {err.min():.3g} à {err.max():.3g} -> config.yaml")
