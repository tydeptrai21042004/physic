#!/usr/bin/env bash
# Candidate legacy environment; requires conda, Internet and CUDA-compatible driver.
set -euo pipefail
ENV_DIR="${1:-$PWD/mmrotate-env}"
command -v conda >/dev/null || { echo 'Install conda first or supply an existing compatible interpreter.' >&2; exit 1; }
conda create -y -p "$ENV_DIR" python=3.10 pip
PY="$ENV_DIR/bin/python"
"$PY" -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --index-url https://download.pytorch.org/whl/cu117
"$PY" -m pip install 'numpy<2' 'yapf==0.40.1' 'mmcv-full==1.7.1' -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
"$PY" -m pip install mmdet==2.28.2 mmrotate==0.3.4 einops timm scipy opencv-python
"$PY" -c 'import torch, mmcv, mmdet, mmrotate; from mmcv.ops import nms_rotated; print(torch.__version__, mmcv.__version__, mmdet.__version__, mmrotate.__version__); assert torch.cuda.is_available(), "CUDA unavailable"'
printf 'Set C2FORMER_PYTHON and MMROTATE_PYTHON to %s after checking both upstream forks.\n' "$PY"
