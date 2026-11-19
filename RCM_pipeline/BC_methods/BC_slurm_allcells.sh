#!/bin/bash
#SBATCH --job-name=<Your BC method>
#SBATCH --output=logs/bc/<>-%j.log
#SBATCH --error=logs/bc/<>-%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00
#SBATCH --mem=256G
#SBATCH --partition=cpu

module load python
source ../source_alpfine.sh
cd BC_methods

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK


#Dependign on BC method

#echo "EQM Coarse for All Cells started"
#python EQM_BC_allcells.py --n_jobs $SLURM_CPUS_PER_TASK 


#echo "dOTC Coarse for All Cells started"
#python dOTC_BC_allcells.py --n_jobs $SLURM_CPUS_PER_TASK


#echo "CDFt Coarse for All Cells started"
#python CDFt_BC_allcells.py --n_jobs $SLURM_CPUS_PER_TASK 




