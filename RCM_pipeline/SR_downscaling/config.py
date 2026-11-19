import os

BASE_DIR = os.environ.get("BASE_DIR", f" |please set your base directory here. ")


SCRATCH_DIR= os.environ.get("SCRATCH_DIR", f"{BASE_DIR}/scratch")
DDIM_PROJ_PATH= os.environ.get("DDIM_PROJ_PATH", f"{BASE_DIR}/ALP-FINEv1.0/Downscaling_Models/DDIM_conditional")
FM_PROJ_PATH= os.environ.get("FM_PROJ_PATH", f"{BASE_DIR}/ALP-FINEv1.0/Downscaling_Models/CFM_conditional")
LDM_PROJ_PATH= os.environ.get("LDM_PROJ_PATH", f"{BASE_DIR}/ALP-FINEv1.0/Downscaling_Models/UNet")
DM_DIR= os.environ.get("Downscaling_Models", f"{BASE_DIR}/ALP-FINEv1.0/Downscaling_Models")
DATASETS_TRAINING_DIR= os.environ.get("DATASETS_TRAINING_DIR", f"{BASE_DIR}/ALP-FINEv1.0/data/preprocessed")
TARGET_DIR= os.environ.get("TARGET_DIR", f"{BASE_DIR}/Processing_and_Analysis_Scripts/data_1971_2023/HR_files_full")
BC_SCRIPTS= os.environ.get("BC_SCRIPTS", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_methods")
BIAS_CORRECTED_DIR_SSP370= os.environ.get("BIAS_CORRECTED_DIR_RCP85", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC")
CH2025_DIR= os.environ.get("CH2025_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC/EQM")
BC_COARSE_EQM_DIR= os.environ.get("BC_COARSE_EQM_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC/EQM_C")
BC_COARSE_CDFT_DIR= os.environ.get("BC_COARSE_CDFT_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC/CDF-t")


BC_COARSE_UNCORRECTED_DIR= os.environ.get("BC_COARSE_UNCORRECTED_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/Swiss")
BC_COARSE_dOTC_DIR= os.environ.get("BC_COARSE_dOTC_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC/dOTC")
BCSR_EQM_Bilinear_DIR= os.environ.get("BCSR_EQM_Bilinear_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear/EQM_C")
BCSR_CDFT_Bilinear_DIR= os.environ.get("BCSR_CDFT_Bilinear_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear/CDF-t")
BCSR_dOTC_Bilinear_DIR= os.environ.get("BCSR_dOTC_Bilinear_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear/dOTC")


BCSR_EQM_Bilinear_UNet_DIR= os.environ.get("BCSR_EQM_Bilinear_UNet_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear_UNet/EQM_C")
BCSR_CDFT_Bilinear_UNet_DIR= os.environ.get("BCSR_CDFT_Bilinear_UNet_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear_UNet/CDF-t")
BCSR_dOTC_Bilinear_UNet_DIR= os.environ.get("BCSR_dOTC_Bilinear_UNet_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear_UNet/dOTC")

BCSR_EQM_Bilinear_UNet_DDIM_DIR= os.environ.get("BCSR_EQM_Bilinear_UNet_DDIM_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/EQM_C")
BCSR_CDFT_Bilinear_UNet_DDIM_DIR= os.environ.get("BCSR_CDFT_Bilinear_UNet_DDIM_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/CDF-t")
BCSR_dOTC_Bilinear_UNet_DDIM_DIR= os.environ.get("BCSR_dOTC_Bilinear_UNet_DDIM_DIR", f"{BASE_DIR}/ALP-FINEv1.0/RCM_pipeline/BC_SR/Bilinear_UNet_DDIM/dOTC")