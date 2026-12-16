#!/bin/bash
# Compute ONE member: folder, input files, conduction1d, check.
#   Usage: calculer_membre.sh <iteration folder> <member index>
#
# Resume: a member is finished when its log ends with
# « FIN NORMALE DU CALCUL ». When the script runs again (for example after
# the job was killed at the end of its allocation), a finished member is
# skipped, and an interrupted member is redone from the start in an emptied
# folder.
set -euo pipefail
# One run per core: each on a single thread.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DOSSIER=$1
I=$2
HERE=$(cd "$(dirname "$0")" && pwd)
MEMBER=$DOSSIER/membres/membre_$(printf %04d "$I")

if [ "$(tail -n 1 "$MEMBER/conduction1d.log" 2>/dev/null)" = "FIN NORMALE DU CALCUL" ]; then
    exit 0
fi
rm -rf "$MEMBER"
mkdir -p "$MEMBER"
python3 "$HERE/preparer_membre.py" "$DOSSIER/parametres.npz" "$I" "$MEMBER"
cd "$MEMBER"
# A real code would read the netCDF file:
#   ncgen -k nc3 -o membre.nc membre.cdl && code membre.nc source_term.txt
if ! "$HERE/../code_jouet/conduction1d" membre.cdl source_term.txt > conduction1d.log 2>&1 \
   || [ "$(tail -n 1 conduction1d.log)" != "FIN NORMALE DU CALCUL" ]; then
    echo "Membre $I : conduction1d a échoué, voir $MEMBER/conduction1d.log" >&2
    exit 1
fi
