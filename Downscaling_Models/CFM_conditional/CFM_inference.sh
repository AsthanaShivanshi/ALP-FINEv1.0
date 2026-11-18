#!/bin/bash
#SBATCH --job-name=L2_CFM_Inference_Test_Set
#SBATCH --output=logs/L2_CFM_Inference_Testset-job_output-%j.txt
#SBATCH --error=logs/L2_CFM_Inference_Testset-job_error-%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

PROJECT_DIR="$PWD"
source "$(dirname "$0")/source_alpfine.sh"
set -e

export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$(dirname "$0")"

which python
python -c "import wandb; print(wandb.__version__)"

python inference_allframes.py --num_steps 10 --num_samples 15
