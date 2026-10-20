#!/bin/bash
# run_BESO_multi.sh -- master job of the MULTI-DIRECTION optimisation (submit from the root folder that
# contains one complete case folder per fall direction).
#   sbatch --export=ALL,VF=0.10,ANGLES="0deg 15deg 30deg min15deg min30deg",BESO_ARGS="--ert 0.05 --t-window 3.5 4.5 --tend 4.5 --tint 0.25 --discard-binout --fresh" run_BESO_multi.sh
# Every iteration submits one submit.sh job per direction (in parallel) and waits for all of them.
#SBATCH --job-name=beso_multi
#SBATCH --nodes=1
#SBATCH --output=beso_multi_%j.out
#SBATCH --error=beso_multi_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=120:00:00

# >>> EDIT: load a Python 3 environment with numpy, scipy and lasso-python, e.g. <<<
# module load python
python -u BESO_hydrogel_multiangle.py --vf "${VF:?set VF}" --angles ${ANGLES:?set ANGLES, e.g. ANGLES=\"0deg 15deg\"} \
       --mode slurm ${BESO_ARGS}
