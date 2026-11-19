#!/bin/bash

# ── USER CONFIGURATION ────────────────────────────────────────────────────────
# Set BASE_DIR to the directory that contains ALP-FINEv1.0/
# Example: export BASE_DIR="/scratch/username/my_project"
export BASE_DIR="${BASE_DIR:?BASE_DIR is not set. Edit source_alpfine.sh or export it before sourcing.}"
# ─────────────────────────────────────────────────────────────────────────────

module load mamba 2>/dev/null || true

eval "$(mamba shell hook --shell=bash)"

mamba activate alpfine

export PROJ_LIB="$(python -c 'import sys; print(sys.prefix)')/share/proj"
echo $PROJ_LIB
