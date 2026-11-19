#!/bin/bash
#SBATCH --job-name=Bilinear_UNet_All_Combos
#SBATCH --output=logs/bcsr/Bilinear_UNet_All_Combos-%A_%a.log
#SBATCH --error=logs/bcsr/Bilinear_UNet_All_Combos-%A_%a.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --mem=128G
#SBATCH --partition=gpu   ## or gpu-h100
#SBATCH --array=0-11      ## 12 blocks of 10 years
#SBATCH --gres=gpu:1

module load python
source "$SLURM_SUBMIT_DIR/source_alpfine.sh"
module load cdo

cd "$SLURM_SUBMIT_DIR"

DM_DIR="${BASE_DIR}/ALP-FINEv1.0/Downscaling_Models"
PYTHON="$(which python)"

export PYTHONPATH="${DM_DIR}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

START_YEARS=(1981 1991 2001 2011 2021 2031 2041 2051 2061 2071 2081 2091)
END_YEARS=(1990 2000 2010 2020 2030 2040 2050 2060 2070 2080 2090 2100)

START_YEAR=${START_YEARS[$SLURM_ARRAY_TASK_ID]}
END_YEAR=${END_YEARS[$SLURM_ARRAY_TASK_ID]}

# Modes possible: bilinear, unet (ddim runs separately in SR_DDIM_ssp370.sh, after these: Asthana Sh)


MODE=${MODE:-unet}

for ENSEMBLE in EQM_C CDF-t dOTC; do
    echo "($START_YEAR-$END_YEAR) started in mode $MODE for ensemble $ENSEMBLE"
    LD_LIBRARY_PATH= LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6" \
        "$PYTHON" -u SR_downscaling/DDIM_inference_allframes_eta0_ssp370.py \
        --start_year $START_YEAR --end_year $END_YEAR --mode $MODE --ensemble $ENSEMBLE
done