# Shared PiperX environment

All active workflows use `/home/thor/flash-aloha/.venv`: camera capture, hand-guided
collection, dataset conversion, masking, tests, and Pi0.5 rollout. The previous
`pi_training/.venv` and its separate dependency lock are no longer used.

## Reproduce the environment

From the repository root:

```bash
bash scripts/setup/shared_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/src/kdl_parser/kdl_parser_py:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The root `pyproject.toml`, `uv.lock`, and `.python-version` own dependency selection.
The core versions match the previously working `lerobot_env2` installation:

| Component | Version |
| --- | --- |
| Python | 3.12.15 |
| LeRobot | 0.7.1, editable checkout at `../lerobot2dir` |
| PyTorch | 2.15.0, CUDA 13.2 build |
| torchvision | 0.29.2 |
| Transformers | 5.22.2 |
| NumPy | 2.2.6 |
| OpenCV | 4.13.0.92, GUI build |
| RealSense SDK Python bindings | 2.59.1.11053 |
| Rerun | 0.33.1 |

Keep `/home/thor/lerobot2dir`: the editable install imports code from it, including
local dataset-tolerance fixes and the checkpoint's Pi0.5 processors. The existing
Conda environment is retained for recovery and other projects; it is not modified
by the root environment setup.

## Native masking dependency

PyKDL must match Python 3.12. On Ubuntu 24.04, install the host packages if absent:

```bash
sudo apt-get install python3-pykdl liborocos-kdl1.5
```

`shared_env.sh` copies and validates the matching host extension inside `.venv`.
For another compatible build, pass its extension file:

```bash
bash scripts/setup/shared_env.sh --module /path/to/PyKDL.cpython-312-aarch64-linux-gnu.so
```

The runtime also needs the shared `liborocos-kdl` library. Nothing in setup opens
CAN or a camera. The repository's pure-Python KDL parser remains under `src/kdl_parser/`.

## OpenCV and dataset compatibility

The uv resolver excludes `opencv-python-headless`: GUI `opencv-python` supplies
the same `cv2` API and supports calibration/tuning windows. A raw `uv pip check`
may report LeRobot's headless-package requirement because it does not recognize
that deliberate substitution. Do not install both OpenCV wheels over one another.
NVIDIA's cuSPARSELt 0.8.1 aarch64 wheel also declares `manylinux2014_sbsa` in its
internal WHEEL metadata. uv's installed-package checker rejects that platform tag,
although the wheel filename is aarch64 and the library is an ARM aarch64 ELF.
This packaging warning also exists in `lerobot_env2`; CUDA execution is checked
separately from package metadata.

The two PiperX exporters use LeRobot 0.7.1's v3.0 dataset API and PyAV/H.264 video.
They preserve source sampling timestamps, state, velocity, actions, task labels,
camera resolution, and episode boundaries. Masking writes a separate dataset and
refuses to overwrite its source. Existing v2.1 data requires an explicit migration
of a separate copy; no existing datasets are migrated by environment setup.

Standalone OpenPI/JAX training is outside this collection/masking/Pi0.5 workflow.
The dataset scripts remain under `pi_training/examples/piperx/` for path continuity,
and run through the root environment:

```bash
uv run python pi_training/examples/piperx/convert_to_lerobot_dataset.py --help
uv run python pi_training/examples/piperx/convert_to_masked_dataset.py --help
.venv/bin/python pi_rollout/pi05_rollout.py --help
```
