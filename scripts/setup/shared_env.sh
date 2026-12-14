#!/usr/bin/env bash
# Recreate the single Python 3.12 environment; never connects to cameras or CAN.
set -euo pipefail
workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
uv sync --project "$workspace_root" --locked --extra dev
"$workspace_root/.venv/bin/python" "$workspace_root/scripts/setup/install_pykdl.py" "$@"
"$workspace_root/.venv/bin/python" - <<'PY'
import cv2
import PyKDL
import pyrealsense2
import torch
import transformers
from importlib.metadata import version
print('LeRobot:', version('lerobot'))
print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda)
print('Transformers:', transformers.__version__)
print('RealSense and PyKDL imports passed; no hardware opened.')
PY
