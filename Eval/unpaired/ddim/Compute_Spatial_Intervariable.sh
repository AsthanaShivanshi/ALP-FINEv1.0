#!/bin/bash
#SBATCH --job-name=Intervariable_Spatial
#SBATCH --array=0-9
#SBATCH --output=logs/bcsr_logs_DDIM/Intervariable_Spatial_%A_%a.log
#SBATCH --error=logs/bcsr_logs_DDIM/Intervariable_Spatial_%A_%a.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --time=08:00:00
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

CSV_DIR="MSE_Analysis_Simplified/BCSR_Stats_DDIM/TP_Rho_bcsr_csv/per_label_csv"

echo "Task: ${TASK_ID} | Label: ${LABEL}"

python MSE_Analysis_Simplified/BCSR_Stats_DDIM/Spatial_TP_rho.py \
  --labels "${LABEL}" \
  --eval_start 2015 \
  --eval_end 2023 


echo "[ok] Finished: ${LABEL}"