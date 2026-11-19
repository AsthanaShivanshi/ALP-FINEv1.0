import os

BASE_DIR = os.environ.get("BASE_DIR", "/path/to/your/data/root")

ALPFINE_DIR = os.environ.get("ALPFINE_DIR", f"{BASE_DIR}/ALP-FINEv1.0")

DATASETS_TRAINING_DIR = os.environ.get("DATASETS_TRAINING_DIR", f"{ALPFINE_DIR}/data/preprocessed")

BC_SCRIPTS = os.environ.get("BC_SCRIPTS", f"{ALPFINE_DIR}/RCM_pipeline/BC_methods")

SCRATCH_DIR = os.environ.get("SCRATCH_DIR", "/scratch/your_username")

CORDEX_CMIP6 = os.environ.get("CORDEX_CMIP6", f"{ALPFINE_DIR}/RCM_pipeline/CORDEX-CMIP6")

TARGET_DIR = os.environ.get("TARGET_DIR", f"{BASE_DIR}/data/preprocessed")

SWISS_DIR = os.environ.get("SWISS_DIR", f"{ALPFINE_DIR}/RCM_pipeline/Swiss")

BILINEAR_DIR = os.environ.get("BILINEAR_DIR", f"{ALPFINE_DIR}/RCM_pipeline/Bilinear")

BC_DIR = os.environ.get("BC_DIR", f"{ALPFINE_DIR}/RCM_pipeline/BC")

BC_SR_DIR = os.environ.get("BC_SR_DIR", f"{ALPFINE_DIR}/RCM_pipeline/BC+SR")

BC_SR_BILINEAR_DIR = os.environ.get("BC_SR_BILINEAR_DIR", f"{BC_SR_DIR}/Bilinear")

BC_SR_BILINEAR_UNET_DIR = os.environ.get("BC_SR_BILINEAR_UNET_DIR", f"{BC_SR_DIR}/Bilinear_UNet")

BC_SR_DDIM_DIR = os.environ.get("BC_SR_DDIM_DIR", f"{BC_SR_DIR}/DDIM")

BC_SR_CFM_DIR = os.environ.get("BC_SR_CFM_DIR", f"{BC_SR_DIR}/CFM")