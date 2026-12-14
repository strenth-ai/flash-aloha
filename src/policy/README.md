# Shared policy dependencies

The standalone ACT/Flow trainer has been removed. Retained modules support the
shared inference code and offline episode previews imported by the PiperX workflow.
`training_utils.py` includes frame preparation used by the masking tuner.
Image transforms reuse `contracts/standard_image_processing.py`; episode readers
preserve saved frame references, timestamps, and continuity boundaries.

For PiperX dataset conversion and masking, use `pi_training/examples/piperx/`.
For Pi0.5 execution, see [`pi_rollout/README.md`](../../pi_rollout/README.md).
