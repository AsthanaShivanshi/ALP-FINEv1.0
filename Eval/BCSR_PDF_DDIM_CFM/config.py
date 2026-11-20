import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent.parent  # ALP-FINEv1.0/

BASE_DIR = os.environ.get("BASE_DIR", str(_ROOT))

DATASETS_TRAINING_DIR        = os.environ.get("DATASETS_TRAINING_DIR",        str(_ROOT / "data/preprocessed"))
MASK_DIR                     = os.environ.get("MASK_DIR",                     str(_ROOT / "data/preprocessed"))
TARGET_DIR                   = os.environ.get("TARGET_DIR",                   str(_ROOT / "data/preprocessed"))
BIAS_CORRECTED_DIR_SSP370    = os.environ.get("BIAS_CORRECTED_DIR_RCP85",     str(_ROOT / "RCM_pipeline/BC"))
CH2025_DIR                   = os.environ.get("CH2025_DIR",                   str(_ROOT / "RCM_pipeline/BC/EQM"))
BC_COARSE_EQM_DIR            = os.environ.get("BC_COARSE_EQM_DIR",            str(_ROOT / "RCM_pipeline/BC/EQM_C"))
BC_COARSE_CDFT_DIR           = os.environ.get("BC_COARSE_CDFT_DIR",           str(_ROOT / "RCM_pipeline/BC/CDFT-t"))
BC_COARSE_UNCORRECTED_DIR    = os.environ.get("BC_COARSE_UNCORRECTED_DIR",    str(_ROOT / "RCM_pipeline/Swiss"))
BC_COARSE_dOTC_DIR           = os.environ.get("BC_COARSE_dOTC_DIR",           str(_ROOT / "RCM_pipeline/BC/dOTC"))

BCSR_EQM_Bilinear_DIR        = os.environ.get("BCSR_EQM_Bilinear_DIR",        str(_ROOT / "RCM_pipeline/BC_SR/Bilinear/EQM_C"))
BCSR_CDFT_Bilinear_DIR       = os.environ.get("BCSR_CDFT_Bilinear_DIR",       str(_ROOT / "RCM_pipeline/BC_SR/Bilinear/CDFT-t"))
BCSR_dOTC_Bilinear_DIR       = os.environ.get("BCSR_dOTC_Bilinear_DIR",       str(_ROOT / "RCM_pipeline/BC_SR/Bilinear/dOTC"))

BCSR_EQM_Bilinear_UNet_DIR   = os.environ.get("BCSR_EQM_Bilinear_UNet_DIR",   str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet/EQM_C"))
BCSR_CDFT_Bilinear_UNet_DIR  = os.environ.get("BCSR_CDFT_Bilinear_UNet_DIR",  str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet/CDFT-t"))
BCSR_dOTC_Bilinear_UNet_DIR  = os.environ.get("BCSR_dOTC_Bilinear_UNet_DIR",  str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet/dOTC"))

BCSR_EQM_Bilinear_UNet_DDIM_DIR  = os.environ.get("BCSR_EQM_Bilinear_UNet_DDIM_DIR",  str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/EQM_C"))
BCSR_CDFT_Bilinear_UNet_DDIM_DIR = os.environ.get("BCSR_CDFT_Bilinear_UNet_DDIM_DIR", str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/CDF-t"))
BCSR_dOTC_Bilinear_UNet_DDIM_DIR = os.environ.get("BCSR_dOTC_Bilinear_UNet_DDIM_DIR", str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/dOTC"))

BCSR_EQM_Bilinear_UNet_CFM_DIR   = os.environ.get("BCSR_EQM_Bilinear_UNet_CFM_DIR",   str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet_CFM/EQM_C"))
BCSR_CDFT_Bilinear_UNet_CFM_DIR  = os.environ.get("BCSR_CDFT_Bilinear_UNet_CFM_DIR",  str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet_CFM/CDF-t"))
BCSR_dOTC_Bilinear_UNet_CFM_DIR  = os.environ.get("BCSR_dOTC_Bilinear_UNet_CFM_DIR",  str(_ROOT / "RCM_pipeline/BC_SR/Bilinear_UNet_CFM/dOTC"))
