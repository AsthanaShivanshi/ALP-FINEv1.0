#!/bin/bash
#SBATCH --job-name=ddim_ensmeans
#SBATCH --output=logs/bcsr/ddim_ensmeans%j.log
#SBATCH --error=logs/bcsr/ddim_ensmeans%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=256G
#SBATCH --time=01-00:00:00
#SBATCH --partition=cpu

module load python

source "$SLURM_SUBMIT_DIR/source_alpfine.sh"

module load cdo

PYTHON="$(which python)"
export OMP_NUM_THREADS=1

#from GP

cases=(
  "Swiss"
  "BC/CDF-t"
  "BC/dOTC"
  "BC/EQM_C"
  "BC/EQM" #CH2025
  "BC_SR/Bilinear/CDF-t"
  "BC_SR/Bilinear/dOTC"
  "BC_SR/Bilinear/EQM_C"
  "BC_SR/Bilinear_UNet/CDF-t"
  "BC_SR/Bilinear_UNet/dOTC"
  "BC_SR/Bilinear_UNet/EQM_C"


  "BC_SR/Bilinear_UNet_DDIM/CDF-t"
  "BC_SR/Bilinear_UNet_DDIM/dOTC"
  "BC_SR/Bilinear_UNet_DDIM/EQM_C"
)



#for c in "${cases[@]}"; do
  #echo "Running model-chain aggreg for: $c......"
  #python SR_downscaling/enspooling.py "$c"
#done


for c in "${cases[@]}"; do
  echo "Running model-chain means for: $c......"
  "$PYTHON" SR_downscaling/ensmeans.py "$c"
done