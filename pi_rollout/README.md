# Local PiperX Pi0.5 rollout

## Standard synchronous rollout

`standard_rollout.py` uses LeRobot's standard Pi0.5 chunk-queue behavior:
predict, execute all `n_action_steps` in order, and predict again from a fresh
observation. For the existing checkpoint this is 50 actions at 60 Hz per chunk.
It reuses the shared synchronous chunk executor rather than calling
`policy.select_action()` on each tick. No actions are skipped, and asynchronous
inference, blending, RTC, temporal aggregation, and interpolation are disabled.
The latest hardware target is refreshed while inference blocks. Masking,
saved processors, controls, debug, and the existing failure exit are retained.
The local adapter currently requires `n_action_steps == chunk_size`.

From the repository root, this command starts the live launcher:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python pi_rollout/standard_rollout.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --prompt 'pick up the blue box'
```

Press `c` to start/pause and `q` to quit. The default is one 900-action episode
(15 seconds of actions, plus inference time and pauses). Add `--persistent` to
keep the model loaded across runs, or `--dry-run --dry-run-steps 101
--dry-run-dataset-dir data/piperx_single` to check recorded inputs without robot
commands. The standard synchronous path has no asynchronous request deadline.

## Standard LeRobot RTC

`standard_rtc.py` calls LeRobot's actual `RTCInferenceEngine` and `dispatch_tick`.
LeRobot owns refill timing, latency estimation, prefix trimming, queue replacement,
action pacing, and bounded waits. It does not use `SmoothedPolicySession`, the
fixed 25+20 schedule, or our sigmoid blending. The upstream dispatch interpolator
uses multiplier 1, which passes each target unchanged. PiperX capture, masking,
checkpoint processors, measured startup pose, and the existing go-to-zero failure
exit remain shared. No robot motion is performed merely by loading the script;
press `c` after startup to begin.

The initial settings match the installed LeRobot `RTCInferenceConfig`: guided
RTC, execution horizon 10, LINEAR prefix attention, guidance weight 10, queue
threshold 30, 10-second request timeout, 120-second startup budget, 5-second
observation age limit, and 1-second starvation grace. The shared camera/feedback
capture checks still apply. LeRobot may pace fresh policy actions below the 60 Hz
motor loop when inference is slow; repeated targets then come from LeRobot itself.
These budgets replace the custom runner's 667 ms deadline.

Run from the repository root:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python pi_rollout/standard_rtc.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --prompt 'pick up the blue box'
```

Controls: `c` starts/pauses, `q` stops the run, `x` exits. The default limit is
900 dispatched policy targets, nominally 15 seconds plus waits/pauses. LeRobot
pacing can repeat targets within that count. Add `--persistent` to load weights
once and use `r` to start each new run. Each run creates a fresh RTC engine; a
worker that fails to shut down prevents policy reuse. This entry point does not
implement the custom runner's recording or debug snapshot options.

Tune native RTC with `--execution-horizon`, `--queue-threshold`,
`--guidance-weight`, `--attention-schedule`, and `--action-timeout-s`.
Add `--dry-run --dry-run-steps 180 --dry-run-dataset-dir data/piperx_single`
to replay recorded inputs at 60 Hz without opening robot hardware. Dry-run
freshness refers to replay time; it does not measure live camera latency.

## Latest action-chain debug snapshot

Add `--debug` to your usual rollout command. It updates four dataclasses in
`pi_rollout/debug_snapshot.py`: `RawArmPrediction`, `BlendedTarget`, `SDKCommand`,
and `MeasuredFeedback`. A background writer atomically replaces
`/tmp/pi05-rollout-debug.json` at up to 10 Hz. It keeps only the latest records,
not a session history. `--debug-file PATH` changes that destination.

The raw prediction includes the full action chunk, selected range, query state,
generation/query IDs and submission/application action steps. The blended
target is updated for every policy action, with its matching raw action index.
Pending predictions do not overwrite the active prediction's debug record.
The SDK record captures the actual encoded CAN joint/gripper payloads after SDK
limits, their send results and the requested target. CAN send success means the
transport accepted a submission; it does not prove controller acceptance or
physical arrival. One additional `last_sdk_problem` slot retains the latest
failed send/command even if later sends succeed; it is cleared for a new run.
Hold/startup/home commands are explicitly identified.

Measured feedback includes positions, velocities, original SDK joint/gripper
timestamps, rates, ages, whether timestamps advanced, and all `GetArmStatus`
fields. Feedback is tagged with the last completed SDK command sequence observed
at the read, not presented as an acknowledgement of that command. During an
inference wait or pause, records can refer to different steps/generations;
use their IDs, phase and timestamps when comparing them. Pausing preserves the
latest evidence. Starting a new run clears it. No camera pixels are saved.

With `--debug`, the existing detailed prediction/per-action terminal prints are
replaced by the latest snapshot. Ordinary scheduling/error messages still print.
Run this in another terminal to print the complete current snapshot as JSON:

```bash
cd /home/thor/flash-aloha
/home/thor/miniforge3/envs/lerobot_env2/bin/python pi_rollout/debug_snapshot.py
```

For a short terminal view, or a complete file export that avoids terminal copy
limits:

```bash
.venv/bin/python pi_rollout/debug_snapshot.py --summary
.venv/bin/python pi_rollout/debug_snapshot.py --output outputs/piperx-debug-capture.json
```

The summary shows the selected raw action rather than the entire chunk, converts
joints to degrees and gripper width to mm, and distinguishes feedback sample age
now from its age when captured. The exported JSON retains the full raw chunk.
Capture while the arm is stuck **before** switching to teach/hand-drag mode;
otherwise the status describes the later manual recovery. Restart the rollout
and monitor after updating these scripts to enable the added driver details.

The same operation is available as `print_logs()` in `debug_snapshot.py`. For a
custom destination, pass `--file PATH` to the printer. Send the JSON file or its
printed output for diagnosis. A paused run retains the latest prediction,
policy target and measured feedback; their timestamps show when they were last
sampled. The printer also reports the snapshot's age. Live SDK/feedback capture
currently supports PiperX. Dry runs populate predictions/targets and leave
SDK/feedback records empty. Without `--debug`, no snapshot writer or SDK hook is
installed. Restart the launcher to enable the flag.

## Read-only Piper status monitor

Run alongside the rollout in a separate terminal:

```bash
cd /home/thor/flash-aloha
/home/thor/miniforge3/envs/lerobot_env2/bin/python \
  pi_rollout/piper_status_monitor.py --can can4
```

This uses the vendored `piper_sdk.C_PiperInterface_V3` directly and connects with
`piper_init=False`. It never enables, homes, clears faults or commands the arm.
It polls every 100 ms and prints JSON on any status-field/flag change, plus a
five-second heartbeat containing the full status. Ctrl+C closes only its own
connection. A separate process gets its own SocketCAN receive socket.

Flags cover unexpected control mode (CAN mode is expected by default), non-normal
arm status, active teaching, error code, all six angle-limit bits, all six
communication bits, and missing/stale status feedback. Individual motor driver
feedback is also included: enable state, collision/stall protection, driver
errors, voltage, temperatures and current. Driver status-bit changes are
reported separately from normal current/temperature changes. `STOP_RECORDING` is an
ordinary stopped-teaching state. To allow any control mode, use
`--expected-ctrl-mode any`. `--interval`, `--heartbeat` and `--stale-seconds`
adjust monitoring only.

The SDK's `REACH_TARGET_POS_FAILED(0x1)` is documented as **not yet reached**.
The monitor reports that field immediately and gives a persistent-state advisory
after five seconds (`--not-reached-seconds`; 0 disables that advisory). Continuous
motion can legitimately keep it set; it is not proof of a failed move or stalled
arm. The monitor reports observations and never takes recovery action.

## Existing rollout workflow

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

## Guided RTC with the existing checkpoint

`pi05_rollout_rtc.py` uses LeRobot's inference-time **guided** RTC with the
existing `pi05_piper_final_v3` checkpoint. It does not require training-time RTC
or a new checkpoint. The ordinary `pi05_rollout.py` entry point retains its
existing behavior. See the [LeRobot RTC modes](https://huggingface.co/docs/lerobot/en/rtc#key-parameters).

The separate `configs/piperx_pi05_rtc.yaml` profile uses **25 execution + 20
inference-overlap + 5 soft-guidance steps**, fitting the 50-action horizon.
It guides each prediction using the previous trajectory after applying the
checkpoint's saved action normalization. The first 20 actions correspond to
the old commands scheduled during inference; the following 5 receive decaying
guidance. At handoff, those 20 elapsed predictions are skipped and an optional
5-step sigmoid crossfade uses the old unexecuted future actions. The script
rejects configurations without enough horizon for guidance and blending.

The scheduler hands off after exactly 20 executed actions, even if inference
finishes early. This is why RTC receives a scheduled delay of 20 steps rather
than the observed wall-clock latency. At 60 Hz, this provides about **333 ms**
of motion coverage. Slower queries hold the last target, without advancing the
action clock, until the **667 ms** request timeout. Guided RTC adds computation;
it does not guarantee uninterrupted motion or eliminate mechanical oscillation.
The second warm-up explicitly exercises guided inference and checks its timeout.

First run against recorded data, without cameras or robot access:

```bash
cd /home/thor/flash-aloha
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
.venv/bin/python pi_rollout/pi05_rollout_rtc.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --prompt 'pick up the blue box' \
  --dry-run --dry-run-dataset-dir data/piperx_single --dry-run-steps 180
```

For a live run, start the camera server using the instructions below, then run:

```bash
cd /home/thor/flash-aloha
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=src:src/kdl_parser/kdl_parser_py:. \
.venv/bin/python pi_rollout/pi05_rollout_rtc.py \
  --local-checkpoint /home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model \
  --checkpoint-fps 60 --prompt 'pick up the blue box' \
  --persistent --debug --max-timesteps 900
```

This live command connects and enables PiperX when starting a run. `r` starts a
run from the persistent menu; `c` starts/pauses motion, `q` returns to the menu,
and `x` unloads the policy and exits. Each run permits 900 policy actions
(15 seconds of motion at 60 Hz, plus pauses and inference holds). Masking,
measured-pose startup, hold behavior, and the existing failure go-to-zero path
are shared with the ordinary runner. Resetting or pausing discards RTC history.

Do **not** pass the old command's `--no-rtc` flag. To compare guided RTC alone
with RTC plus crossfading, use `--blending-method none`. Guidance can be tuned
with `--rtc-guidance-weight` (default 10) and `--rtc-soft-steps` (default 5);
soft-guidance/blending steps must fit the remaining prediction horizon.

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
available. This opens `can4` (the USB-to-CAN adapter), enables the PiperX arm,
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
