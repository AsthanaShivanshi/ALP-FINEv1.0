#!/bin/bash
#SBATCH --job-name=1_3km_Spatial_Autocorr
#SBATCH --array=0-9
#SBATCH --output=logs/bcsr_logs_DDIM/1_4km_Spatial_Autocorr_%A_%a.log
#SBATCH --error=logs/bcsr_logs_DDIM/1_4km_Spatial_Autocorr_%A_%a.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --time=12:00:00
#SBATCH --partition=cpu

module load python
source ../Downscaling_Models/diffscaler.sh
cd ../Processing_and_Analysis_Scripts

BASELINES=(
  "EQM + Bilinear"
  "CDF-t + Bilinear"
  "dOTC + Bilinear"
  "EQM + Bilinear + U-Net"
  "CDF-t + Bilinear + U-Net"
  "dOTC + Bilinear + U-Net"
  "EQM + Bilinear + U-Net + DDIM"
  "CDF-t + Bilinear + U-Net + DDIM"
  "dOTC + Bilinear + U-Net + DDIM"
  "fine-scale EQM"
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is not set}"

LABEL="${BASELINES[$TASK_ID]}"

CSV_DIR="MSE_Analysis_Simplified/BCSR_Stats_DDIM/Correlogram_bcsr_csv/per_label_lagged_rho_1_4km"

echo "Task: ${TASK_ID} | Label: ${LABEL}"

python MSE_Analysis_Simplified/BCSR_Stats_DDIM/Spatial_Autocorrelation.py \
  --labels "${LABEL}" \
  --eval_start 2015 \
  --eval_end 2023 \
  --min_lag 1 \
  --max_lag 4 \
  --standardize \
  --time_batch 100 


echo "[ok] Finished: ${LABEL}"