"""Modèle d'adaptateur entre esmda et un code de calcul à fichier d'entrée « à placeholders ».

    python adaptateur.py preparer   <dossier>   # parametres.npz -> <dossier>/cas_XXX/<fichier d'entrée>
    python adaptateur.py rassembler <dossier>   # <dossier>/cas_XXX/<résultats> -> <dossier>/sorties.npz

Entre les deux, les cas sont lancés (soumission cluster ou boucle locale) par calcul.yaml.
Seules les trois zones « À ADAPTER » dépendent du code.
"""
import re
import sys
from pathlib import Path

import numpy as np

# ---------------- À ADAPTER (1) : fichier d'entrée du code ----------------
GABARIT = Path(__file__).with_name("gabarit_donnees.txt")   # fichier d'entrée avec placeholders
FICHIER_ENTREE = "donnees.txt"                              # nom attendu par le code dans chaque cas


def placeholders(p, i):
    """Placeholder -> texte, pour le cas i. p : contenu de parametres.npz."""
    def liste(v):
        return " ".join(f"{x:.10g}" for x in np.atleast_1d(v))
    return {
        # "@ABS0@": liste(p["conductivite.abscisse"]),
        # "@ORD0@": liste(p["conductivite"][i]),
        # "@H@":    liste(p["coefficient_echange"][i]),
    }


# ---------------- À ADAPTER (2) : lecture des résultats d'un cas ----------------
def lire_cas(dossier_cas):
    """-> {série: (abscisses, valeurs)} pour un cas, noms = section « sorties » du YAML."""
    # Exemple : un fichier « temps T1 T2 T3 » par cas.
    # t, *T = np.loadtxt(dossier_cas / "resultats.txt", unpack=True)
    # return {"thermocouple_1": (t, T[0]), "thermocouple_2": (t, T[1]), "thermocouple_3": (t, T[2])}
    raise NotImplementedError("lire_cas : à adapter au format de sortie du code")


# ---------------- À ADAPTER (3) : nom des dossiers de cas ----------------
def dossier_cas(dossier, i):
    return dossier / f"cas_{i:03d}"


# ---------------- générique : ne pas modifier ----------------
def preparer(dossier):
    with np.load(dossier / "parametres.npz") as f:
        p = dict(f)
    ne = len(next(v for k, v in p.items() if not k.endswith(".abscisse")))
    gabarit = GABARIT.read_text(encoding="utf-8")
    oublies = set(re.findall(r"@\w+@", gabarit)) - set(placeholders(p, 0))
    if oublies:
        sys.exit(f"adaptateur : placeholders du gabarit sans valeur : {', '.join(sorted(oublies))}")
    for i in range(ne):
        texte = gabarit
        for cle, valeur in sorted(placeholders(p, i).items(), key=lambda kv: -len(kv[0])):   # longs d'abord
            texte = texte.replace(cle, valeur)
        d = dossier_cas(dossier, i)
        d.mkdir(exist_ok=True)
        (d / FICHIER_ENTREE).write_text(texte, encoding="utf-8")
    print(f"  [adaptateur] {ne} cas préparés dans {dossier}")


def rassembler(dossier):
    with np.load(dossier / "parametres.npz") as f:
        ne = len(next(f[k] for k in f if not k.endswith(".abscisse")))
    cas = [lire_cas(dossier_cas(dossier, i)) for i in range(ne)]
    sorties = {}
    for serie in cas[0]:
        t = np.asarray(cas[0][serie][0], dtype=float)
        lignes = []
        for i, c in enumerate(cas):
            ti, yi = (np.asarray(a, dtype=float) for a in c[serie])
            # abscisses différentes d'un cas à l'autre (pas de temps adaptatif) : on ramène sur celles du cas 0
            lignes.append(yi if ti.shape == t.shape and np.allclose(ti, t) else np.interp(t, ti, yi, left=np.nan, right=np.nan))
        sorties[serie], sorties[f"{serie}.abscisse"] = np.stack(lignes), t
    np.savez(dossier / "sorties.npz", **sorties)
    print(f"  [adaptateur] {ne} cas rassemblés -> {dossier / 'sorties.npz'}")


if __name__ == "__main__":
    action, dossier = sys.argv[1], Path(sys.argv[2])
    {"preparer": preparer, "rassembler": rassembler}[action](dossier)
