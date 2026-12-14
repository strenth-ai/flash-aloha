# Flash ALOHA: PiperX data collection and Pi0.5 rollout

This checkout focuses on collecting PiperX demonstrations, converting and masking
the dataset, and running a trained Pi0.5 policy through `pi_rollout/`.
The standalone ARX practice/setup tools, Rebot setup/export tools, ACT/Flow
training/server launchers, and ALOHA robot examples have been removed.

## Environment and hardware

Collection, dataset export, masking, and Pi0.5 rollout share the root `.venv`.
It uses Python 3.12.15 and the LeRobot/PyTorch/Transformers versions from
`lerobot_env2`. The Conda environment remains available as a fallback.
Set up and activate the shared environment from the repository root:

```bash
bash scripts/setup/shared_env.sh
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD/src/kdl_parser/kdl_parser_py:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

The setup synchronizes `uv.lock` and installs the host's matching PyKDL extension.
On this Ubuntu 24.04 system, the native dependency is `python3-pykdl` plus
`liborocos-kdl1.5`. See [shared environment details](docs/shared_environment.md).

The [PiperX task](src/config/tasks/piperx_single.yaml) selects `can0`,
`video_overhead` and `video_left`, 60 Hz actions, and `data/piperx_single`.
Match it and [the camera configuration](src/config/cameras/cam_config.yaml) to
your physical setup. See [arm bring-up](docs/arm_bringup.md).

## Collect demonstrations

Start the RealSense server in one terminal:

```bash
python src/camera_utils/camera_server_realsense.py --no-robologger
```

For the shared-memory collection workflow, start the joint stream in a second
terminal, then the collector in a third:

```bash
python scripts/piperx_joint_stream.py --task-config piperx_single
```

```bash
python scripts/run.py collect piperx_single
```

The collector uses the running joint stream when available, or connects directly
in teaching mode. Press `s` to start/end a take, `d` to delete the last saved take,
and Ctrl+C to exit. Each take is capped at 15 seconds by the task configuration.
Optional tools are `scripts/piperx_practice.py` for hand-drag practice and
`scripts/piperx_collection_gui.py` for joint and camera visualization.

## Convert and mask the dataset

Run from the repository root using the same environment:

```bash
uv run python pi_training/examples/piperx/convert_to_lerobot_dataset.py \
  --data-dir data/piperx_single \
  --repo-id <namespace>/piperx-single

uv run python pi_training/examples/piperx/convert_to_masked_dataset.py \
  --source-dir /path/to/lerobot/dataset \
  --repo-id <namespace>/piperx-single-masked \
  --masking-strategy end_effector
```

Both exporters write LeRobot v3.0 datasets locally. Masking defaults to
`calibration/masking/piperx/masking.tuned.yaml` and writes a separate dataset.
Keep camera intrinsics/extrinsics, the Piper URDF, `src/kdl_parser/`, and the
shared `Masker`. See [dataset details](docs/raw_training.md) and
[calibration](docs/calibration.md). `scripts/setup/calibrate_masking.py` and
`scripts/setup/tune_masking.py` remain available.

## Run Pi0.5

Use [pi_rollout/README.md](pi_rollout/README.md) for the complete recorded-data,
live, and persistent-mode commands, checkpoint path, and controls.
Stop the collection/joint-stream processes before rollout so the rollout owns CAN.
The RealSense server remains the camera source.

`pi_rollout/pi05_rollout.py` runs the policy, `local_pi05.py` loads a local
checkpoint, and `smoothing.py` blends actions. Inference applies the calibrated
mask to each live observation. Dataset masking is a separate preprocessing step.

## Shared code and verification

The rollout still imports modules from `src/inference/`, and PiperX collection
uses `wait_for_cameras` from `src/recording/record_episode_single.py`.
Those shared modules and their policy, capture, hardware, and recording dependencies
remain in the checkout. The remaining workflow launcher supports `collect`,
`view`, and `replay`; policy execution uses `pi_rollout/` directly.

Offline tests use synthetic observations and simulated hardware:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest scripts/tests pi_rollout/tests
```

See [safe exit behavior](docs/safe_exit.md), [recording](src/recording/README.md),
and [image preprocessing](docs/image_preprocessing.md).

## Licence and vendored code

See [LICENSE](LICENSE). Retained SDKs and third-party components keep their
own licences in their respective directories.
