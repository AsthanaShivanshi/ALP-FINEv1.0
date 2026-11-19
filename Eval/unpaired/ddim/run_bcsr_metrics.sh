#!/bin/bash
#SBATCH --job-name=DDIM_trends
#SBATCH --output=logs/bcsr_logs/DDIM_trends%j.log
#SBATCH --error=logs/bcsr_logs/DDIM_trends%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --time=03:00:00
#SBATCH --partition=cpu

module load python

source ../Downscaling_Models/diffscaler.sh

cd ../Processing_and_Analysis_Scripts



#python MSE_Analysis_Simplified/BCSR_Stats_DDIM/metrics_table_4.py \
  #--mode pss \
  #--eval_start 2015 \
  #--eval_end 2023 \
 #--verbose_loader



#python MSE_Analysis_Simplified/BCSR_Stats_DDIM/metrics_table_4.py \
  #--mode mbe \
  #--eval_start 2015 \
  #--eval_end 2023 \
 #--verbose_loader


#######################################################

#with Ensmeans  : needs time series. 


#python MSE_Analysis_Simplified/BCSR_Stats_DDIM/spearman_spatial_table.py \
  #--mask_hr_file ../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc \
  #--eval_start 2015 \
  #--eval_end 2023 \
  #--plot_dir MSE_Analysis_Simplified/BCSR_Stats_DDIM/Figures



#python MSE_Analysis_Simplified/BCSR_Stats_DDIM/Autocorrelation_Spatial_Table.py \
  #--mask_hr_file ../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc \
  #--eval_start 2015 \
  #--eval_end 2023 \
  #--plot_dir MSE_Analysis_Simplified/BCSR_Stats_DDIM/Figures



#python MSE_Analysis_Simplified/BCSR_Stats_DDIM/delta_log_pdf.py

python MSE_Analysis_Simplified/BCSR_Stats_DDIM/trends.py \
  --mask_hr_file ../Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc


#python MSE_Analysis_Simplified/BCSR_Stats_DDIM/log_pdf_facet.py  





#------#



