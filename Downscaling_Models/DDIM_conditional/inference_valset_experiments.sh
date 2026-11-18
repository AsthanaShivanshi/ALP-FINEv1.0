#!/bin/bash
#SBATCH --job-name=DDIM_Valset_experiment
#SBATCH --output=logs/valset_experiments/DDIM_Valset_experiment-job_output-%j.log
#SBATCH --error=logs/valset_experiments/DDIM_Valset_experiment-job_error-%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=15:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --array=0-49

set -e

PROJECT_DIR="$PWD"
source "$PROJECT_DIR/source_alpfine.sh"

export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

cd "$PROJECT_DIR/DDIM_conditional"

PARAMS=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$PROJECT_DIR/DDIM_conditional/param_grid.txt")
S=$(echo "$PARAMS" | awk '{print $1}')
NUM_SAMPLES=$(echo "$PARAMS" | awk '{print $2}')

echo "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "S=$S NUM_SAMPLES=$NUM_SAMPLES"

python experiment_Nsteps_Nsamples.py --S "$S" --num_samples "$NUM_SAMPLES"