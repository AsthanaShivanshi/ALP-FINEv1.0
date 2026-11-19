#!/bin/bash
#SBATCH --job-name=delta_PDF_AllModels
#SBATCH --output=logs/bcsr_logs/delta_PDF_AllModels_%j.log
#SBATCH --error=logs/bcsr_logs/delta_PDF_AllModels_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --time=12:00:00
#SBATCH --partition=cpu



module load python

source ../Downscaling_Models/diffscaler.sh

cd ../Processing_and_Analysis_Scripts



python MSE_Analysis_Simplified/BCSR_PDF_DDIM_CFM/delta_log_pdf.py



#------#



