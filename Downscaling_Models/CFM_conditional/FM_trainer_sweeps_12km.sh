#!/bin/bash
#SBATCH --job-name=BILINEAR_L2_CFM_noise_to_target_sweep_12km
#SBATCH --output=logs/BILINEAR_L2_CFM_noise_sweep_job_output-%j.txt
#SBATCH --error=logs/BILINEAR_L2_CFM_noise_sweep_job_error-%j.txt
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=02-00:00:00
#SBATCH --mem=64G
#SBATCH --partition=gpu-rtx
#SBATCH --gres=gpu:1


PROJECT_DIR="$PWD"

source "$(dirname "$0")/source_alpfine.sh"

set -e
export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1


cd "$(dirname "$0")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

which python
python -c "import wandb; print(wandb.__version__)"



#python inference_single_frame_hierarchy.py --idx 20 --num_samples 2 --num_steps 10
#python inference_allframes.py --num_samples 3 --num_steps 10

#python train.py --config-name FM_bivariate_config_bilinear.yaml
