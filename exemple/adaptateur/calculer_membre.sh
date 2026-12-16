#!/bin/bash
# Compute ONE member: folder, input deck, thermo1d, check.
#   Usage: calculer_membre.sh <iteration folder> <member index>
#
# Resume: a member is finished when its log ends with
# « FIN NORMALE DU CALCUL ». When the script runs again (for example after
# the job was killed at the end of its allocation), a finished member is
# skipped, and an interrupted member is redone from the start in an emptied
# folder.
set -euo pipefail
# One run per core: each on a single thread (otherwise numpy starts one per
# core, for each run).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DOSSIER=$1
I=$2
HERE=$(cd "$(dirname "$0")" && pwd)
MEMBER=$DOSSIER/membres/membre_$(printf %04d "$I")

if [ "$(tail -n 1 "$MEMBER/thermo1d.log" 2>/dev/null)" = "FIN NORMALE DU CALCUL" ]; then
    exit 0
fi
rm -rf "$MEMBER"
mkdir -p "$MEMBER"
python3 "$HERE/preparer_membre.py" "$DOSSIER/parametres.npz" "$I" "$MEMBER/thermo1d.dat"
cd "$MEMBER"
if ! "$HERE/../code_jouet/thermo1d" thermo1d.dat > thermo1d.log 2>&1 \
   || [ "$(tail -n 1 thermo1d.log)" != "FIN NORMALE DU CALCUL" ]; then
    echo "Membre $I : thermo1d a échoué, voir $MEMBER/thermo1d.log" >&2
    exit 1
fi
