import os

BASE_DIR         = os.environ.get("BASE_DIR", "/path/to/your/project")

INPUT_DIR_12KM   = os.environ.get("INPUT_DIR_12KM",   f"{BASE_DIR}/data/input")
OUT_DIR_12KM     = os.environ.get("OUT_DIR_12KM",     f"{BASE_DIR}/data/output")
PIPELINE_SCRIPTS = os.environ.get("PIPELINE_SCRIPTS", f"{BASE_DIR}/Preprocessing")
