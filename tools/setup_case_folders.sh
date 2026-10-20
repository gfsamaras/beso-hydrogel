#!/bin/bash
# setup_case_folders.sh -- build the run folders of one specimen from a bundle made by build_specimen.py.
#
#   bash setup_case_folders.sh            (run inside the bundle folder <SPEC>_BESO2026)
#
# Bundle layout expected:
#   common/   F_Mesh_mat_mapped.k element_ids.txt Parameters.k RunFemur.dyn SimControl.k SAM_TEST.k
#             BCs2_S2S.k BCMaterials2.k bonemats/{ELASTIC_MATS.k,001_Prop_Bone_10node.k}
#   angles/<angle>/  FemurTransformation.k DistalBC.k Potting.k        (one folder per fall direction)
#   scripts/  the files of beso/ and slurm/ of this repository
# Creates:
#   single/<SPEC>_<angle>/   one complete case folder + scripts per fall direction (single-direction runs)
#   multi/                   scripts + <angle>/ case folders (multi-direction run)
# Existing case folders are not overwritten.
set -e
B=$(cd "$(dirname "$0")" && pwd)
SPEC=$(basename "$B" _BESO2026)
ANGLES=${ANGLES:-"0deg 15deg 30deg min15deg min30deg"}
case_folder () {   # $1 = angle, $2 = destination
  if [ -e "$2/RunFemur.dyn" ]; then echo "  $2 exists - skipped"; return; fi
  mkdir -p "$2/bonemats"
  cp "$B"/common/{BCs2_S2S.k,BCMaterials2.k,Parameters.k,RunFemur.dyn,SAM_TEST.k,SimControl.k,element_ids.txt,F_Mesh_mat_mapped.k} "$2/"
  cp "$B"/common/bonemats/{ELASTIC_MATS.k,001_Prop_Bone_10node.k} "$2/bonemats/"
  cp "$B"/angles/$1/{FemurTransformation.k,DistalBC.k,Potting.k} "$2/"
  echo "  $2"
}
scripts () { cp "$B"/scripts/*.py "$B"/scripts/*.sh "$1/"; }
echo "single-direction folders:"
for a in $ANGLES; do case_folder $a "$B/single/${SPEC}_$a"; scripts "$B/single/${SPEC}_$a"; done
echo "multi-direction folder:"
for a in $ANGLES; do case_folder $a "$B/multi/$a"; done
scripts "$B/multi"
echo "done."
