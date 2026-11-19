#!/bin/bash
#SBATCH --job-name=CMIP6_Preprocessing
#SBATCH --output=BC_methods/logs/preprocessing_CMIP6.log
#SBATCH --error=BC_methods/logs/preprocessing_CMIP6.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00
#SBATCH --mem=128G
#SBATCH --partition=cpu

source source_alpfine.sh

module load cdo
export PYTHONPATH="${ALPFINE_DIR}/RCM_pipeline/BC_methods:${PYTHONPATH}"
mkdir -p logs

python model_runs_preprocessing.py