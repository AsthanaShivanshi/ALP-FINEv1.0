#!/bin/bash
#SBATCH --job-name=logpdf
#SBATCH --output=logs/sr_logs/logpdf_%j.log
#SBATCH --error=logs/sr_logs/logpdf_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --mem=256G
#SBATCH --partition=cpu

source ../Downscaling_Models/diffscaler.sh

export PYTHONPATH="$PROJECT_DIR"


module load cdo


export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1


cd ../Processing_and_Analysis_Scripts

which python

python -c "import wandb; print(wandb.__version__)"


#python MSE_Analysis_Simplified/Paper_Stats/cobweb_metrics.py

#python MSE_Analysis_Simplified/Paper_Stats/rapsd.py

#python MSE_Analysis_Simplified/Paper_Stats/rapsd_plot.py

#python MSE_Analysis_Simplified/Paper_Stats/FSS.py

python MSE_Analysis_Simplified/Paper_Stats/plot_pdfs.py
