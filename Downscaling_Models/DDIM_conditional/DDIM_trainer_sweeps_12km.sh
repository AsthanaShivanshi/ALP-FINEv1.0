#!/bin/bash
#SBATCH --job-name=L2_BILINEAR_cosine
#SBATCH --output=logs/L2_BILINEAR_DDIM_cosine_job_output-%j.log
#SBATCH --error=logs/L2_BILINEAR_DDIM_cosine_job_error-%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01-15:00:00
#SBATCH --mem=256G
#SBATCH --partition=gpu-rtx
#SBATCH --gres=gpu:1

PROJECT_DIR="$PWD"
source "$PROJECT_DIR/source_alpfine.sh"
set -e

export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1


cd "$PROJECT_DIR/DDIM_conditional"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

which python
python -c "import wandb; print(wandb.__version__)"

python train.py --config-name DDIM_bivariate_config_bilinear.yaml 