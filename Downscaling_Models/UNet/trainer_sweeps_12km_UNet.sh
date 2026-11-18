#!/bin/bash
#SBATCH --job-name=BILINEAR_UNet_MSE
#SBATCH --output=logs/BILINEAR_UNet%j.log
#SBATCH --error=logs/BILINEAR_UNet%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=20:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu-rtx
#SBATCH --gres=gpu:1


#Do not run +++, as python scripts or modules.. bash#######

PROJECT_DIR="$PWD"

source "$PROJECT_DIR/source_alpfine.sh"

set -e

export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

cd "$PROJECT_DIR/UNet"

#python train_UNet_bilinear.py \
    #--config-name UNet_bivariate_config_12km_bilinear #For training

#python Inference_valset_UNet_bilinear.py #For inference 