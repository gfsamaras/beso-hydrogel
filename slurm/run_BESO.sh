#!/bin/bash
# run_BESO.sh -- master job of a SINGLE-DIRECTION optimisation (submit from the case folder).
#   sbatch --export=ALL,VF=0.10,BESO_ARGS="--ert 0.05 --t-window 3.5 4.5 --tend 4.5 --tint 0.25 --discard-binout --fresh" run_BESO.sh
# The optimiser submits one submit.sh job per iteration.  If the job stops (wall time, node failure),
# submit it again WITHOUT --fresh: it resumes from beso_state.npz.
#SBATCH --job-name=beso_hydrogel
#SBATCH --nodes=1
#SBATCH --output=beso_%j.out
#SBATCH --error=beso_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=120:00:00

# >>> EDIT: load a Python 3 environment with numpy, scipy and lasso-python, e.g. <<<
# module load python
python -u BESO_hydrogel.py --vf "${VF:?set VF, e.g. sbatch --export=ALL,VF=0.10 run_BESO.sh}" --mode slurm ${BESO_ARGS}
