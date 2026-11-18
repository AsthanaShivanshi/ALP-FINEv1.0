#!/bin/bash
#SBATCH --job-name=FM_Valset_experiment
#SBATCH --output=logs/CFM_Valset_experiment-job_output-%A_%a.txt
#SBATCH --error=logs/CFM_Valset_experiment-job_error-%A_%a.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=15:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --array=0-49

set -e

PROJECT_DIR="$PWD"

source "$(dirname "$0")/source_alpfine.sh"

export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

cd "$(dirname "$0")"

PARAMS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$(dirname "$0")/param_grid.txt")
NUM_STEPS=$(echo "$PARAMS" | awk '{print $1}')
NUM_SAMPLES=$(echo "$PARAMS" | awk '{print $2}')

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "NUM_STEPS=$NUM_STEPS NUM_SAMPLES=$NUM_SAMPLES"

python experiment_Nsteps_Nsamples.py --num_steps "$NUM_STEPS" --num_samples "$NUM_SAMPLES"
