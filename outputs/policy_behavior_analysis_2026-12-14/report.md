# PiperX Pi0.5 policy behavior analysis — 14 December 2026

> Follow-up: chunk continuity has now been patched. When old future actions are exhausted, the runner bridges from the latest commanded target into the new prediction over five actions (about 83 ms). It preserves the 25+25 schedule and 667 ms deadline, bounds the transition between the last and incoming targets, and clears assumed velocity after inference waits. The smoothing and local-runtime suites passed 49 tests; no live model or hardware validation was performed. See [current rollout documentation](../../pi_rollout/README.md). The investigation below describes the pre-fix code and dataset evidence.

Read-only code and dataset investigation. No model inference or live hardware operations were performed. Existing source edits were preserved. Episode indices below are zero-based.

## Main findings

The dataset includes post-grasp motion; a universal cutoff at gripper closure does not explain the behavior. There is confirmed training-data contamination and a confirmed limit in the current asynchronous blending behavior. Both can contribute to repeated replanning at the grasp pose. A failing-run command/feedback trace is still required to attribute the physical stall to model outputs or the controller.

## Dataset identity verified against the checkpoint

Checkpoint: `/home/thor/.cache/huggingface/hub/models--Deviant65--pi05_piper_final_v3/snapshots/57df922652f7deaa7f063850f12c8cf413fb9127/checkpoints/009000/pretrained_model`.

Its saved `train_config.json` names `local/piper_final_v3`, Hugging Face model-repository revision `95bd817e75fdf9776375758a78add0e8aa382f20`. Both `dataset.episodes` and `dataset.exclude_episodes` are null. Only small metadata/action files were downloaded for inspection; the training videos were already local.

The revision's action/state Parquet and both video files have exactly the same SHA-256 hashes as the files in `data/piperx-single-lerobot_masked`. Thus the local dataset findings apply to the saved training dataset, despite the different directory names. Details: [dataset_identity.json](dataset_identity.json).

The dataset contains 57 episodes, 35,546 frames at 60 Hz, with the task `pick up the blue box`.

## Does recording stop at the grasp?

No, not generally. Using a downward crossing of 35 mm as a numerical marker, 52 episodes have 1.65–8.73 seconds of subsequent recording. Their largest individual-joint motion range after that crossing is 12.37–92.26 degrees. This threshold is an analysis marker, not a grasp-success detector.

| Episode | Total time | Marker time | Recording afterward | Largest post-marker joint range |
| --- | ---: | ---: | ---: | ---: |
| 6 | 6.67 s | 2.82 s | 3.83 s | 66.22 deg |
| 13 | 9.68 s | 4.50 s | 5.17 s | 88.40 deg |
| 26 | 10.55 s | 5.77 s | 4.77 s | 92.26 deg |

Sampled raw-camera frames corresponding to episodes 6 and 13 show grasping followed by the robot and object leaving the overhead view. This supports pickup/retraction. It does not establish that every episode teaches a complete return-home/release sequence.

## Concrete training-data problems

- **Episode 35:** 574 frames (9.57 s). Across the whole episode, every arm joint stays within a maximum range of 0.243 degrees. A near-static interval lasts about 9.38 s; gripper width changes from 27.1 to about 31 mm. Sampled video shows the object changing position while the robot is out of view. This is not a clean robot pickup demonstration.
- **Episode 15:** 900 frames (15 s). The arm is effectively stationary from approximately 0.8 to 14.98 s, with width held at 32.9 mm. About 95% of its 50-frame windows have less than 0.5 degrees of motion in every arm joint. Sampled frames show scene/object changes during that stationary tail.
- **Episode 18:** all 538 gripper state values AND action targets equal 70 mm, although sampled raw-camera frames show a pickup. This is a concrete mismatch between the visible behavior and recorded gripper labels. The investigation does not establish why the recorded width was wrong.
- **Episode 30:** only 2.9 s; sampled frames show a human arranging the box and the robot out of view. It warrants manual exclusion/review as a setup take.

All 57 retained raw manifests say `success`. However, `src/recording/record_piperx.py:220` automatically writes that decision whenever a take ends normally. It is not a grasp-success check. Export validation checks completeness, retention, alignment and shape, not visual task completion (`pi_training/examples/piperx/convert_to_lerobot_dataset.py:48`).

This is direct evidence that idle/setup behavior and inconsistent grip targets entered the saved training dataset. It supports, but does not prove, a learned tendency to hold the arm while revising the gripper target near grasping.

## Why the approach can move backward and forward

The checked-in local profile executes 25 steps with 25 steps of async overlap at 60 Hz and a 50-action prediction horizon (`pi_rollout/configs/piperx_pi05_local.yaml:5`). Each normal handoff consumes prediction indices 25–49 and retains that 25-action suffix as `full_actions` (`pi_rollout/pi05_rollout.py:346`; `src/inference/policy_chunks.py:436`).

On the following handoff, blending asks for old-plan indices starting at 25. The retained old plan has length 25, so `blend_actions` returns the incoming chunk unchanged (`pi_rollout/smoothing.py:37`). There are no time-aligned old future actions left to crossfade. Therefore the configured sigmoid blending operates at the first async handoff, but not subsequent handoffs under this exact profile.

A small offline reproduction using the actual blending function, old target 0 and incoming target 1, gives:

- First handoff, 50 old actions: first five targets `[0.1824, 0.2891, 0.4256, 0.5744, 0.7109]`.
- Later handoff, 25 old actions: first five targets `[1, 1, 1, 1, 1]` — incoming chunk unchanged.

Independent model predictions can consequently revise the target abruptly, including backward corrections. The checkpoint has no trained RTC and local `rtc_metadata()` returns an empty dictionary (`pi_rollout/local_pi05.py:134`), so each prediction is not constrained by an RTC prefix to continue the prior plan. This is a plausible contributor, not a measurement of the actual reported reversals.

Inference slower than 25/60 = 417 ms also exhausts the executable window. The runner then holds the last full target until a response arrives or the configured 667 ms deadline expires (`pi_rollout/pi05_rollout.py:419`). Such a wait can cause hesitation, but by itself does not explain an indefinite gripper open/close cycle.

The earlier 10-execution/40-overlap setting is mentioned in repository history/docs; current code rejects it. It should not be treated as the active cause without confirming an older process/config was used.

## Why repeated gripper commands do not mean the arm is blocked in a gripper routine

The hardware backend sends six joint targets and one gripper-width target on every submission (`src/hardware/backends/piperx.py:148`). The gripper routine sends a width command without waiting for closure (`vendor/piper_arm_sdk/robot.py:201`). There is no grasp-confirmed transition, automatic lift/return state, gripper deadband/latch, or task-progress recovery in this rollout path.

The recorder explicitly sets its action label to the measured qpos (`src/recording/record_piperx.py:130`), and the exporter preserves it at the same row (`pi_training/examples/piperx/convert_to_lerobot_dataset.py:250`). All 35,546 training rows satisfy `action == observation.state`, including gripper width. For hand-guided joint demonstrations this is understandable: later horizon elements still encode future movement. For the gripper it means the data records achieved width, not necessarily the closing target/effort that caused contact. A learned object-width target does not by itself guarantee a firm grasp. This is a label-semantics concern, not proof that every such target fails.

The checkpoint uses a single observation with visual and proprioceptive memory disabled. If nearly unchanged observations repeatedly produce a hold/close prediction, there is no separate task state to force a lift. Moving the robot and resuming changes the observation; the resume code also clears queued predictions (`pi_rollout/pi05_rollout.py:921`). The reported temporary recovery is consistent with that mechanism, but cannot exclude controller/contact faults.

## Evidence needed from one failing run

Use the existing `joints step=... cmd_deg=... measured_deg=... max_error_deg=...` messages (`pi_rollout/pi05_rollout.py:956`) alongside gripper command/measurement logs.

- Arm command remains nearly fixed while gripper command varies: the policy/execution output is stalled.
- Arm command changes substantially but measured joints do not: investigate controller state, contact or tracking failure.
- `Waiting for inference` messages: identify a timing hold separately.

`joints query=... span_deg` currently covers the full prediction, including the skipped prefix. Inspect executed targets as well before claiming that predicted future arm motion reached the hardware.

Recommended work order: review/filter the suspect demonstrations and gripper labels; preserve enough future horizon for continuous chunk handoffs; collect a failing-run command/feedback trace before changing actuator behavior. No source/config/dataset changes were made in this investigation.

[Key sampled episodes](key_episodes.jpg) · [All sampled frames](dataset_contact_sheet.jpg) · [Per-episode measurements](episodes.csv) · [Training dataset analysis](actual_training_dataset_analysis.json)
