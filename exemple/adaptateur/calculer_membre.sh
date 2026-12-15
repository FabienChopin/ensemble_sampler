#!/bin/bash
# Calcule UN membre : dossier, jeu de données, thermo1d, vérification.
#   Utilisation : calculer_membre.sh <dossier de l'itération> <indice du membre>
#
# Reprise : un membre est fini quand son journal se termine par « FIN NORMALE DU CALCUL ».
# Relancé (par exemple après une coupure des ressources), un membre fini n'est pas refait ;
# un membre interrompu est refait depuis le début, dans un dossier vidé.
set -euo pipefail
# Un calcul par cœur : chacun sur un seul fil (sinon numpy en lance un par cœur, pour chaque calcul).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DOSSIER=$1
I=$2
ICI=$(cd "$(dirname "$0")" && pwd)
MEMBRE=$DOSSIER/membres/membre_$(printf %04d "$I")

if [ "$(tail -n 1 "$MEMBRE/thermo1d.log" 2>/dev/null)" = "FIN NORMALE DU CALCUL" ]; then
    exit 0
fi
rm -rf "$MEMBRE"
mkdir -p "$MEMBRE"
python3 "$ICI/preparer_membre.py" "$DOSSIER/parametres.npz" "$I" "$MEMBRE/thermo1d.dat"
cd "$MEMBRE"
if ! "$ICI/../code_jouet/thermo1d" thermo1d.dat > thermo1d.log 2>&1 \
   || [ "$(tail -n 1 thermo1d.log)" != "FIN NORMALE DU CALCUL" ]; then
    echo "Membre $I : thermo1d a échoué, voir $MEMBRE/thermo1d.log" >&2
    exit 1
fi
