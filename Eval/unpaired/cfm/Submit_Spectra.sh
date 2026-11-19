#!/bin/bash
#SBATCH --job-name=Spectra_BCSR
#SBATCH --output=logs/bcsr_logs/Spectra_BCSR_%j.log
#SBATCH --error=logs/bcsr_logs/Spectra_BCSR_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=512G
#SBATCH --time=04:00:00
#SBATCH --partition=cpu


module load python

source ../Downscaling_Models/diffscaler.sh

cd ../Processing_and_Analysis_Scripts



python MSE_Analysis_Simplified/BCSR_Stats/metrics_table_4.py \
  --mode rapsd \
  --eval_start 2015 \
  --eval_end 2023 \
  --verbose_loader


#------#



