#!/bin/bash
#SBATCH --job-name=delta_PDF_CFM
#SBATCH --output=logs/bcsr_logs/delta_PDF_CFM_%j.log
#SBATCH --error=logs/bcsr_logs/delta_PDF_CFM_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --time=10:00:00
#SBATCH --partition=cpu



module load python

source ../Downscaling_Models/diffscaler.sh

cd ../Processing_and_Analysis_Scripts



#python MSE_Analysis_Simplified/BCSR_Stats/trends.py \
  #--mask_hr_file ../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc

#python MSE_Analysis_Simplified/BCSR_Stats/metrics_table_4.py \
#  --mode pss \
#  --eval_start 2015 \
#  --eval_end 2023 \
# --verbose_loader



#python MSE_Analysis_Simplified/BCSR_Stats/metrics_table_4.py \
#  --mode mbe \
#  --eval_start 2015 \
#  --eval_end 2023 \
# --verbose_loader


#######################################################

#with Ensmeans  : needs time series.


#python MSE_Analysis_Simplified/BCSR_Stats/spearman_spatial_table.py \
#  --mask_hr_file ../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc \
#  --eval_start 2015 \
#  --eval_end 2023 \
#  --plot_dir MSE_Analysis_Simplified/BCSR_Stats/Figures



#python MSE_Analysis_Simplified/BCSR_Stats/Autocorrelation_Spatial_Table.py \
#  --mask_hr_file ../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc \
#  --eval_start 2015 \
#  --eval_end 2023 \
#  --plot_dir MSE_Analysis_Simplified/BCSR_Stats/Figures


python MSE_Analysis_Simplified/BCSR_Stats/delta_log_pdf.py

#python MSE_Analysis_Simplified/BCSR_Stats/log_pdf_facet.py


#------#



