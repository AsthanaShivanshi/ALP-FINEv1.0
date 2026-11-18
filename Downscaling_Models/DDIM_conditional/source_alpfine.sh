#!/bin/bash

module load mamba 2>/dev/null || true   

eval "$(mamba shell hook --shell=bash)"

mamba activate alpfine

# PROJ_LIB for geo libraries — derived from the active environment
export PROJ_LIB="$(python -c 'import sys; print(sys.prefix)')/share/proj"
echo $PROJ_LIB
