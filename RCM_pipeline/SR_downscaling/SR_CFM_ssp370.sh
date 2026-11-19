#!/bin/bash
#SBATCH --job-name=BCSR_CFM_allcells
#SBATCH --output=logs/bcsr/BCSR_CFM_allcells-%A_%a.log
#SBATCH --error=logs/bcsr/BCSR_CFM_allcells-%A_%a.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu-h100,gpu,gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --array=0-33

set -eo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    PROJECT_ROOT="$SLURM_SUBMIT_DIR"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

source "$PROJECT_ROOT/source_alpfine.sh"
set -u

cd "$PROJECT_ROOT"

export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export PYTHONNOUSERSITE=1

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

PYTHON="$(which python)"


if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    YEAR=$((1981 + SLURM_ARRAY_TASK_ID))
else
    YEAR=2015 #only for debugging runs.. not used for submission to slurm,. check DEBUG False to run full sampling : AsthanaSh
fi

echo "Starting CFM downscaling for year $YEAR"

for ENSEMBLE in EQM_C CDF-t dOTC; do
    echo "Year $YEAR started CFM for ensemble $ENSEMBLE"
    "$PYTHON" SR_downscaling/CFM_inference_allframes_ssp370.py \
        --start_year "$YEAR" \
        --end_year "$YEAR" \
        --ensemble "$ENSEMBLE" \
        --num_steps 10
    echo "CFM year $YEAR finished for $ENSEMBLE"
done
