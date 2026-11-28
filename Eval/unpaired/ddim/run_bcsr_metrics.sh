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

cd "$(dirname "${BASH_SOURCE[0]}")"
source ../../../Downscaling_Models/DDIM_conditional/source_alpfine.sh



python metrics_table_4.py \
  --mode pss \
  --eval_start 2015 \
  --eval_end 2023 \
  --verbose_loader &
PSS_PID=$!

python metrics_table_4.py \
  --mode mbe \
  --eval_start 2015 \
  --eval_end 2023 \
  --verbose_loader &
MBE_PID=$!

wait $PSS_PID || { echo "[FAIL] PSS exited with error"; exit 1; }
wait $MBE_PID || { echo "[FAIL] MBE exited with error"; exit 1; }


#######################################################

#with Ensmeans  : needs time series.

#python spearman_spatial_table.py \
  #--eval_start 2015 \
  #--eval_end 2023 \
  #--plot_dir Figures

#python Autocorrelation_Spatial_Table.py \
  #--eval_start 2015 \
  #--eval_end 2023 \
  #--plot_dir Figures

#python delta_log_pdf.py

python trends.py

#python log_pdf_facet.py





#------#



