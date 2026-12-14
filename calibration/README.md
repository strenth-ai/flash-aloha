# PiperX calibration files

The camera serials are configured in `src/config/cameras/cam_config.yaml`.
PiperX projected masks use camera intrinsics/extrinsics under `masking/piperx/`
and the robot model under `urdf/`.

- `masking/piperx/masking.yaml`: base PiperX mask configuration.
- `masking/piperx/masking.tuned.yaml`: tuned mask used by dataset conversion and local Pi0.5 rollout.
- `masking/`: calibration measurements, saved views, and mask definitions.
- `start_positions/` and `start_position.npz`: retained legacy poses for existing configurations.

PiperX collection uses teaching mode. The local Pi0.5 rollout holds the freshly
measured pose at startup and does not require a saved start-position file.
See [camera calibration](../docs/calibration.md),
[mask conventions](masking/README.md), and [Pi0.5 rollout](../pi_rollout/README.md).
