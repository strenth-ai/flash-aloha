# Findings from the supplied live rollout log

The full `/tmp/piperx-gripper-debug.log` was available and has been copied to this directory alongside the user's filtered excerpt. This investigation read files only; no robot commands, model execution, or source/config changes were performed.

## Normal stop at the episode action cap

The full log contains exactly 900 action entries, numbered 0–899, followed by the persistent `Policy loaded. r: new run...` menu. It has no traceback or `Run failed` message. This is normal episode exhaustion, not task-success detection or an inference timeout.

The default derives from `src/config/tasks/piperx_single.yaml:20` (15-second collection duration), multiplied by the 60 Hz rate in `src/config/task_config.py:344`. `pi_rollout/pi05_rollout.py:529` uses those episode steps unless `--max-timesteps` is specified; the live loop ends at that action count at line 918. Waiting and pausing do not advance the action count, so 900 actions need not finish in 15 seconds of wall time.

Adding `--max-timesteps 3600` to the existing rollout command provides 60 seconds of nominal action playback. It does not change the per-request 667 ms inference deadline or the hardware watchdog.

## Gripper reopening is present in the raw model prediction

| Step | Commanded width | Measured width | Meaning |
| --- | ---: | ---: | --- |
| 850 | 63.7 mm | 64.6 mm | Open before the closing segment |
| 874 | 28.7 mm | 34.4 mm | Closing |
| 875 | 28.7 mm | 34.0 mm | Next handoff starts at held command |
| 879 | 61.2 mm | 37.1 mm | Reopening requested over the bridge |
| 899 | 33.2 mm | 36.1 mm | Closing requested again |

Raw query 34's executed slice goes from about 65 mm to 29 mm. Raw query 35's executed slice begins around 62 mm and ends around 33 mm. Therefore the incoming prediction already contains the large reopening target; the bridge gradually reaches it over five actions. This rules out the bridge independently inventing that reopening and rules out a purely measured-width oscillation with a steady command.

Source-traced timing: the 25+25 scheduler submits the successor query immediately after each handoff. Query 35 is therefore requested around action 850, when the same observation used by the live logger reports a 64.6 mm measured gripper width. Meanwhile query 34 commands closure during actions 850–874. Query 35 is applied at 875 using its 25-step offset, but its planned width at that offset remains around 62 mm. It effectively schedules closure later again.

`LocalPi05Runtime.rtc_metadata()` returns `{}` at `pi_rollout/local_pi05.py:134`; the new prediction is not conditioned on the old action prefix. This explains how conflicting close schedules can repeatedly reopen the gripper. The logs demonstrate conflicting predictions; they do not identify whether the model's scheduling error comes from training examples, scene ambiguity, start state, or another model/input issue.

## Inference waits and arm motion

There are 23 `Waiting for inference` messages. The 25-action window covers about 417 ms; when it is exhausted, the last target is held. The printed 667 ms value is the request deadline, not a report that the deadline was exceeded. Each logged wait resumes; none causes the observed normal exit.

The measured arm pose is nearly identical at action-boundary samples 825, 850 and 875. Command/measurement errors at those samples reach 1.663, 3.512 and 1.927 degrees, respectively. Thus a late arm tracking plateau is visible as well; the log lacks controller/driver status, contact information and executed joint targets between boundaries to establish its cause.

Separately, the first action has a largest command/measurement difference of 41.964 degrees. The robot starts near zero while the policy requests a substantially different pose. That is an observed start-state mismatch and could affect early tracking; it does not explain away the confirmed late gripper replanning conflict.

[Full log](piperx-gripper-debug.log) · [Parsed key values](summary.json)
