#!/bin/bash
module load python

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

source "$PROJECT_ROOT/source_alpfine.sh"
module load cdo

PYTHON="$(which python)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

START_YEARS=(2011 2021)
END_YEARS=(2020 2030)

START_YEAR=${START_YEARS[$SLURM_ARRAY_TASK_ID]}
END_YEAR=${END_YEARS[$SLURM_ARRAY_TASK_ID]}

MODE=${MODE:-bilinear} #modes possible : bilinear, unet, ......ddim is in a separate .sh script...,,.. should be run sequentially. 


for ENSEMBLE in EQM_C CDF-t dOTC; do
    echo "($START_YEAR-$END_YEAR) started in mode $MODE for ensemble $ENSEMBLE"
    "$PYTHON" SR_downscaling/DDIM_inference_allframes_eta0_ssp370.py --start_year $START_YEAR --end_year $END_YEAR --mode $MODE --ensemble $ENSEMBLE
    echo "$MODE for ssp370 ($START_YEAR-$END_YEAR) finished for $ENSEMBLE"
done