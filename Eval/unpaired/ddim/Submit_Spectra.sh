#!/bin/bash
#SBATCH --job-name=DDIM_Spectra_BCSR_STATS
#SBATCH --output=logs/bcsr_logs/DDIM_Spectra_BCSR_STATS_%j.log
#SBATCH --error=logs/bcsr_logs/DDIM_Spectra_BCSR_STATS_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=512G
#SBATCH --time=04:00:00
#SBATCH --partition=cpu


module load python

source ../Downscaling_Models/diffscaler.sh

cd ../Processing_and_Analysis_Scripts



python MSE_Analysis_Simplified/BCSR_Stats_DDIM/metrics_table_4.py \
  --mode rapsd \
  --eval_start 2015 \
  --eval_end 2023 \
  --verbose_loader


#------#



