# Local PiperX Pi0.5 rollout

`pi05_rollout.py --local-checkpoint` loads a LeRobot Pi0.5 checkpoint and its saved
preprocessor/postprocessor in the rollout process. It keeps the existing
`SmoothedPolicySession` asynchronous chunk scheduling and sigmoid blending. It
uses the same `Masker` and tuned PiperX calibration that produced the masked
training videos. Images remain native 640×480 through masking and shared BGR to
RGB conversion; LeRobot's Pi0.5 model owns its 224×224 resize on both training
and inference. State and velocity come from the same observation.

Local checkpoints default to `configs/piperx_pi05_local.yaml`: 25 execution
steps and 25 overlap steps at 60 Hz, with a separate **667 ms request timeout**
(`execution.inference_timeout_ms`). The action window lasts about 417 ms within
the checkpoint's 50-action horizon. The execution window must cover the overlap,
and their sum must fit the horizon. The former 10-execution/40-overlap profile
violated this constraint and repeatedly held the last target; it is now rejected
before model loading or hardware connection. The remote profile retains its
20-step overlap and its overlap-derived timeout. An explicit `--config` overrides
this selection. Requests exceeding the configured timeout still stop execution.

When a chunk ends while inference is pending, the runner reports a wait and holds
the latest target until the prediction arrives or its 667 ms request deadline
expires. These waits do not advance the executed-action counters. An exhausted
chunk without a pending request still raises an error. When enough old future
actions remain, blending crossfades only unexecuted, time-aligned predictions;
the skipped prefix of an earlier query is never replayed. With the default
25+25 profile, later handoffs exhaust the old prediction. They instead use a
five-action boundary bridge from the latest commanded target and its recent
command velocity to the incoming trajectory. Extrapolation stays between the
latest command and each incoming target, including gripper width. After an
inference hold the bridge starts at rest; pausing clears its history. This
preserves the 417 ms action coverage and 667 ms deadline, but eases the new
targets over about 83 ms and can briefly lag them. It smooths handoff jumps;
it cannot remove reversals requested within the policy's new trajectory.

For grasp-stall diagnosis, each prediction logs the range of motion predicted
for all six joints (`joints query=... span_deg`). Local runs also print commanded
and measured joint angles and their largest difference at each chunk boundary
(`joints step=... cmd_deg=... measured_deg=... max_error_deg=...`). These are
diagnostics only. PiperX joint angles are displayed in degrees; its gripper
commands and measurements remain widths in metres (0.026 means 26 mm).

Use the shared root `.venv` (Python 3.12.15). Run
`bash scripts/setup/shared_env.sh` from the repository root to reproduce it.
Its LeRobot, PyTorch, torchvision, and Transformers versions match `lerobot_env2`.
The Conda environment remains an unchanged fallback. This command is an
offline timing diagnostic using recorded frames, with no robot connection.
From the repository root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
.venv/bin/python pi_rollout/pi05_rollout.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --no-rtc --prompt 'pick up the blue box' \
  --dry-run --dry-run-dataset-dir data/piperx_single
```

The prompt above is the task label in the local masked PiperX dataset; confirm
it matches the dataset used for this checkpoint. The local path defaults to `end_effector` with
`calibration/masking/piperx/masking.tuned.yaml`, as confirmed for this
checkpoint. Pass `--masking-config` explicitly if its training calibration was
stored elsewhere. `--checkpoint-fps` asserts the training action rate; it does
not set the rollout rate. The checkpoint's training dataset, PiperX task, and
recorded episodes are 60 Hz. Passing `--checkpoint-fps 15` fails before model
loading. Playing the 60 Hz action sequence at 15 Hz would change its timing.

A recorded-data run using the previous 25-execution/25-overlap profile and two warm-up queries completed
579 simulated action steps and submitted 25 policy queries over 600 loop
iterations. All 23 handoffs used the configured 25-step overlap, and no request
exceeded the 417 ms deadline. A subsequent live run exceeded that deadline,
and a later run exceeded the 30-step (500 ms) deadline. The subsequent 40-step
(667 ms) budget caused repeated holds because only 10 actions remained per
prediction. A 50-action horizon can support at most 25 overlap steps in this
fixed-overlap scheduler. The separate request timeout is now restored to 667 ms;
inference taking 417–667 ms causes a bounded hold between chunks, and slower
requests fail explicitly. Continuous execution without these holds requires
faster inference or a checkpoint with a longer trained horizon. The corrected
scheduler has been checked with synthetic action streams; live model timing
remains unverified.

## Live PiperX rollout

Start the RealSense camera server in a separate terminal and leave it running:

```bash
.venv/bin/python \
  src/camera_utils/camera_server_realsense.py --no-robologger
```

The overhead camera publishes 640×480 at 60 fps and the wrist camera publishes
640×480 at 30 fps, as configured in `src/config/cameras/cam_config.yaml`.
These are camera capture rates; policy actions still run at 60 Hz. The capture
contract checks actual frame timestamps and rejects stale or skewed frames.
The RobotMQ cache uses a retained frame when the latest camera frames exceed
the 100 ms spread limit. The selected frames keep their original timestamps and
matching pixels, and must still pass the 100 ms age limit (the default limits,
overridable with `CAMERA_MAX_SKEW_MS` and `CAMERA_MAX_AGE_MS`). Capture never waits
for another camera frame.

Run the same command without `--dry-run` after both camera streams are
available. This opens `can0` (the USB-to-CAN adapter), enables the PiperX arm,
and holds its freshly measured joint and gripper positions as the start pose;
it does not require a saved start-position file or move to one at startup.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
.venv/bin/python pi_rollout/pi05_rollout.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --no-rtc --prompt 'pick up the blue box'
```

Press `c` to start or pause, `s` or `f` to finish an episode, and `q` to quit.
During pauses and while a policy chunk is pending, the arm holds the latest
commanded target. The local session discards pending chunks across a pause.
The first local warm-up query initializes CUDA; the second must fit the
local profile's 667 ms request timeout before the rollout starts. The
existing PiperX adapter reads joint angles, gripper width, and motor speeds
from separate SDK feedback results, as explicitly approved for this live mode.
The OpenPI WebSocket mode is unchanged.

On a PiperX camera, policy, feedback, command, or watchdog failure after the arm
connects, the failure path commands `PiperAdapter.move_to_rest()` once: six joint
angles to zero at speed 30, with the gripper closed. It does not call `abort()`
or wait for `h`. The zero command is sent without waiting for physical arrival;
the run then cleans up and reports the original error. If CAN or the controller
cannot accept the zero command, the error is reported without an abort fallback.
An existing controller emergency stop is not automatically cleared. Other robot
backends retain their damping-and-`h` failure handling.
Cleanup finishes the SDK receive threads before another persistent run reconnects
the cached CAN interface. Startup waits up to one second for gripper feedback;
missing feedback still fails the run.

## Keep the policy loaded between runs

Add `--persistent` to keep the local model and its processors in memory until
you quit the launcher. From the repository root, with the camera server running:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
.venv/bin/python pi_rollout/pi05_rollout.py \
  --persistent \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --no-rtc --prompt 'pick up the blue box'
```

- At the loaded-policy menu, press `r` to connect and prepare a new run.
- During a run, `c` starts/pauses, `s`/`f` finishes an episode, and `q` stops
  the run and returns to the menu with the policy still loaded. `x` exits the
  launcher directly. Each new run starts paused.
- A run defaults to one 900-action episode (15 seconds at 60 Hz), then returns
  to the menu. Use `--max-timesteps` and `--num-rollouts` to change this.
- After an error or Ctrl+C during a PiperX run, the arm is commanded to zero
  as described above. Once cleanup finishes, fix the issue and press `r` at
  the menu.
- At the menu, `q`, `x`, or Ctrl+C exits and unloads the model.

Each retry creates camera readers and waits up to 15 seconds for fresh,
timestamp-validated frames from the current cache before connecting the arm.
Preview images left from an earlier run cannot satisfy this check. The run
uses the freshly measured PiperX pose, clears old action chunks, and repeats
warm-up queries without reloading weights. Pending inference must finish before
cleanup can complete. Camera, policy, and hardware errors are reported; retries
require `r` and never start motion automatically. A terminated process or a
hung/fatal CUDA runtime still requires restarting the script. Changes to task YAML or Python code also
require a launcher restart.
