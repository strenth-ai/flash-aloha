# Shared inference code

The PiperX operator entry point is
[`pi_rollout/pi05_rollout.py`](../../pi_rollout/README.md).
The standalone ACT/Flow server and its mode launcher have been removed.

- `inference_direct.py`: shared image, control, and runtime helpers still imported by Pi0.5 rollout.
- `inference_remote.py`: shared `PolicyRuntime`, metadata validation, and episode helpers.
- `shared_hardware.py`: shared start-action validation and hardware integration helpers.
- `policy_chunks.py`: asynchronous scheduling, overlap checks, and RTC prefix handling.
- `policy_transport.py`: WebSocket transport and timing helpers.

These modules reuse the capture, image, action, and recording contracts. Keep
their transitive dependencies even when a module's original name refers to
another policy workflow.
