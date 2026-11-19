#!/bin/bash
#SBATCH --job-name=Compute_BC_CH2025
#SBATCH --output=logs/bc/Compute_BC_CH2025_output-%j.log
#SBATCH --error=logs/bc/Compute_BC_CH2025_error-%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03-00:00:00
#SBATCH --mem=256G
#SBATCH --partition=cpu

module load python
source ../source_alpfine.sh
cd BC_methods

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python CH2025_method_EQM_allcells.py --n_jobs "$SLURM_CPUS_PER_TASK"
