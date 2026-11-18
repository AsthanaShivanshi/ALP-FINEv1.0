#!/bin/bash
#SBATCH --job-name=L2_DDIM_BILINEAR_Inference_Testset
#SBATCH --output=logs/L2_DDIM_BILINEAR_Inference_Testset_job-%j.log
#SBATCH --error=logs/L2_DDIM_BILINEAR_Inference_Testset_job-%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=20:00:00
#SBATCH --mem=256G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

PROJECT_DIR="$PWD"
source "$PROJECT_DIR/source_alpfine.sh"
set -e

export PYTHONPATH="$PROJECT_DIR"
export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

cd "$PROJECT_DIR/DDIM_conditional_simplified"


python inference_allframes_etaxx.py --S 30 --num_samples 10 
