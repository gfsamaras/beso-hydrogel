#!/bin/bash
# submit.sh -- runs ONE LS-DYNA simulation (RunFemur.dyn) in the folder it is submitted from.
# Submitted by BESO_hydrogel.py / BESO_hydrogel_multiangle.py with  `sbatch --wait submit.sh`
# once per iteration (and per fall direction); you normally never call it yourself.
# NOTE: all #SBATCH lines must stay ABOVE the first command, otherwise SLURM ignores them.
#SBATCH -n 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2000
#SBATCH --time=02:00:00            # one solve takes ~10 min; a short limit is scheduled faster

# >>> EDIT: your LS-DYNA executable and licence settings (or export them before submitting) <<<
LSDYNA_EXE=${LSDYNA_EXE:?set LSDYNA_EXE to the LS-DYNA SMP executable}
export LSTC_LICENSE=${LSTC_LICENSE:-network}
export LSTC_LICENSE_SERVER=${LSTC_LICENSE_SERVER:?set LSTC_LICENSE_SERVER to your licence server}

NCPU=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$NCPU

# ncpu < 0: SMP consistency mode (identical results for identical input); d=nodump: no restart files
"$LSDYNA_EXE" i=./RunFemur.dyn d=nodump memory=900m ncpu=-$NCPU

# keep only what the optimiser reads (binout, messag): drop the large plot / detailed-element files
rm -f d3plot d3plot[0-9]* eloutdet
