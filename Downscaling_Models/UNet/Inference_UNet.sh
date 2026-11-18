#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

ENV_PREFIX="$PROJECT_DIR/.micromamba/envs/alpfine"

PYTHON="$ENV_PREFIX/bin/python"

export PATH="$ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$PROJECT_DIR"
export PYTHONNOUSERSITE=1

unset LD_LIBRARY_PATH
export LD_PRELOAD="$ENV_PREFIX/lib/libstdc++.so.6"

export WANDB_MODE=online
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

echo "Python: $PYTHON"
"$PYTHON" -c "import torch; from skimage.transform import resize; print('Torch + skimage OK')"

"$PYTHON" -u UNet/Inference_UNet_bilinear.py