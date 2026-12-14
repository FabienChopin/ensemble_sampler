"""Écrit le CDL d'UN membre : le cas de base, où seules les variables nommées dans
parametres.npz (donc dans config.yaml) prennent les valeurs du membre.

Utilisation : python3 preparer_membre.py <parametres.npz> <indice du membre> <base.cdl> <membre.cdl>
puis, pour un code qui lit du netCDF3 :  ncgen -k nc3 -o membre.nc membre.cdl

Le cas de base est le CDL d'un cas normal du code (ncdump cas.nc > cas_de_base.cdl).
Règles :
  - un paramètre de config.yaml porte le nom de la variable du CDL qu'il remplace ;
  - scalaire : remplace la valeur (ou toutes les valeurs d'un tableau, ex. une densité
    par maille devient uniforme) ;
  - courbe : la discrétisation de config.yaml remplace celle du cas de base : taille de
    la dimension, abscisse et valeurs. L'abscisse est l'autre variable déclarée sur la
    dimension de la courbe : il doit y en avoir une et une seule. Unités : celles du code ;
  - tout le reste du cas de base est recopié tel quel.
Les nombres sont écrits avec tous leurs chiffres (repr). Format attendu : celui de ncdump.
"""
import re
import sys
from pathlib import Path

import numpy as np


def declaration(entete, nom):
    """« double k(n_k) ; » -> ['n_k'] ; [] pour un scalaire ; None si la variable n'existe pas."""
    m = re.search(rf"^\s*\w+\s+{re.escape(nom)}\s*(?:\(([^)]*)\))?\s*;", entete, re.M)
    if m is None:
        return None
    return [d.strip() for d in m.group(1).split(",")] if m.group(1) else []


def valeurs(data, nom):
    """Valeurs de la variable « nom » dans la section data: du CDL."""
    m = re.search(rf"^\s*{re.escape(nom)}\s*=(.*?);", data, re.M | re.S)
    if m is None:
        sys.exit(f"« {nom} » n'a pas de valeurs dans la section data: du cas de base")
    return np.array(m.group(1).split(","), float)


def remplacer(data, nom, v):
    texte = ", ".join(repr(float(x)) for x in v)
    return re.sub(rf"^(\s*{re.escape(nom)}\s*=).*?;", lambda m: f"{m.group(1)} {texte} ;",
                  data, count=1, flags=re.M | re.S)


def cdl_membre(base, p, i):
    """base : texte du cas de base ; p : {nom: tableau} de parametres.npz ; i : indice du membre."""
    entete, data = base.split("\ndata:", 1)
    for nom in (n for n in p if not n.endswith(".abscisse")):
        dims = declaration(entete, nom)
        if dims is None:
            sys.exit(f"« {nom} » (config.yaml) n'est pas une variable du cas de base")
        v = np.atleast_1d(p[nom][i])
        if f"{nom}.abscisse" in p:
            sur_dim = (re.findall(rf"^\s*\w+\s+(\w+)\s*\(\s*{re.escape(dims[0])}\s*\)\s*;", entete, re.M)
                       if len(dims) == 1 else [])
            abscisse = [n for n in sur_dim if n != nom]
            if len(abscisse) != 1:
                sys.exit(f"« {nom} » : courbe attendue sur une dimension portant une seule autre "
                         f"variable (son abscisse) ; trouvé {abscisse}")
            x = p[f"{nom}.abscisse"]
            entete, ok = re.subn(rf"^(\s*{re.escape(dims[0])}\s*=\s*)\d+", rf"\g<1>{x.size}",
                                 entete, count=1, flags=re.M)
            if not ok:
                sys.exit(f"« {nom} » : dimension « {dims[0]} » introuvable ou UNLIMITED")
            data = remplacer(data, abscisse[0], x)
        else:
            n = valeurs(data, nom).size
            v = np.full(n, v[0]) if v.size == 1 else v
            if v.size != n:
                sys.exit(f"« {nom} » : {v.size} valeurs pour {n} dans le cas de base")
        data = remplacer(data, nom, v)
    return entete + "\ndata:" + data


if __name__ == "__main__":
    parametres, i, base, sortie = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    with np.load(parametres) as f:
        p = dict(f)
    sortie.write_text(cdl_membre(base.read_text(encoding="utf-8"), p, i), encoding="utf-8")
