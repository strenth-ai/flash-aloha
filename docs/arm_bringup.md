# Connecting PiperX (operator-run)

Stop arm controllers before reconfiguring CAN. Identify the USB-CAN interface:

```bash
ip -br link
```

For the configured `can4` adapter, bring native SocketCAN up at 1 Mbit/s:

```bash
sudo ip link set can4 down
sudo ip link set can4 type can bitrate 1000000
sudo ip link set can4 up
ip -details -statistics link show can4
```

`scripts/setup/activate_arm 0` performs the same interface setup for `can4`.
Match the adapter to `robot.arms.left.can_interface` in
[`piperx_single.yaml`](../src/config/tasks/piperx_single.yaml).
The backend must be `robot.type: piperx`, with `model: PiperX`.

Collection uses [`scripts/piperx_joint_stream.py`](../scripts/piperx_joint_stream.py)
and [`src/recording/record_piperx.py`](../src/recording/record_piperx.py).
The joint stream owns the arm when collection reads shared memory; stop it
before starting a policy rollout. `scripts/piperx_practice.py` is optional.

PiperX uses the vendored `piper_arm_sdk` adapter and `piper_sdk`. The removed ARX
tuning and saved-pose setup workflows are not prerequisites for PiperX.
The local rollout starts from the freshly measured pose.

See [the main workflow](../README.md), [mask calibration](calibration.md), and
[Pi0.5 rollout instructions](../pi_rollout/README.md).
