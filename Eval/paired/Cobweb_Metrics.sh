#!/bin/bash
#SBATCH --job-name=logpdf
#SBATCH --output=logs/sr_logs/logpdf_%j.log
#SBATCH --error=logs/sr_logs/logpdf_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --mem=256G
#SBATCH --partition=cpu

source ../../Downscaling_Models/DDIM_conditional/source_alpfine.sh

export PYTHONPATH="$PROJECT_DIR"


module load cdo


export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1


cd "$(dirname "$0")"

which python

python -c "import wandb; print(wandb.__version__)"


#python cobweb_metrics.py

#python rapsd.py

#python rapsd_plot.py

#python FSS.py

python plot_pdfs.py
