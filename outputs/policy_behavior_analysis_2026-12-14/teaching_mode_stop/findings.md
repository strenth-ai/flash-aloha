# Snapshot findings — teaching mode was manual recovery

The user confirmed the arm stopped first and the teach button was pressed afterward to move it back. Therefore the later monitor's TEACHING_MODE readings are not evidence that teaching mode caused the original stop.

## Earlier pasted snapshot (CAN_CTRL)

Recovered the complete blended-target, SDK-command and measured-feedback objects from the truncated attachment. At generation 3, policy step 909, query 36, raw action index 34:

- Raw selected target equals blended target exactly.
- Blended target equals SDK requested target exactly.
- Encoded joint targets match the requested values to millidegree rounding (largest difference under 0.0005 degrees).
- Joint frames 0x155, 0x156, 0x157 and gripper frame 0x159 all returned SEND_MESSAGE_SUCCESS.
- There was no retained SDK send problem.
- Arm status was CAN_CTRL / NORMAL / MOVE_J, error code 0, with all reported arm-level limit/communication bits false.
- Joint and gripper feedback were 200 Hz, about 4 ms old when sampled; both timestamps advanced.
- Joint 4 requested 61.719 degrees versus measured 58.450 degrees. This is a static difference, not by itself proof of a failed response: the feedback was sampled before command sequence 1194 and explicitly references previous sequence 1193.

These observations rule out losing/changing that target in blending or SDK encoding and show a successful transport submission. They do not prove physical attainment or firmware acceptance.

## Complete file available locally (after manual intervention)

Preserved the complete file as snapshot.json. It is a later snapshot with active generation 8 / paused_hold; the last policy target is from generation 7, step 741. Its measured-feedback status is TEACHING_MODE. The last SDK command is a later paused hold. Those components must not be treated as a single pre-intervention sample.

The monitor attachment contains later TEACHING_MODE heartbeats with NORMAL arm status, zero error code and fresh 200 Hz feedback. Given the user's chronology these reflect manual recovery.

## Next diagnostic capture

Added compact --summary output and direct --output PATH export to avoid terminal truncation. Added cached per-motor driver feedback to the rollout snapshot and independent monitor: enable, collision, stall, driver error, voltage, temperatures and current. It reads GetArmLowSpdInfoMsgs without sending motor-control commands.

Restart both processes to load these additions. Capture the exported file while stopped but BEFORE using teach/hand-drag mode. This supplies lower-level driver status absent from the existing evidence. No motion, mode switching, fault clearing, or other live hardware operations were performed during this analysis.
