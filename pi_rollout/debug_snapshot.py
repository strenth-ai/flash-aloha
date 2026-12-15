#!/usr/bin/env python3
"""Latest-only Pi0.5 action-chain snapshot. Run this file to print its saved JSON."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import uuid

try:
    from .piper_status_monitor import read_drivers, read_status
except ImportError:  # python pi_rollout/debug_snapshot.py
    from piper_status_monitor import read_drivers, read_status

DEFAULT_DEBUG_FILE = "/tmp/pi05-rollout-debug.json"


def _vector(values):
    return [float(v) for v in values]


def _matrix(values):
    # Policy responses are (1, horizon, dim), executable actions may be 1D/2D.
    if hasattr(values, "tolist"):
        values = values.tolist()
    if values and isinstance(values[0], list) and values[0] and isinstance(values[0][0], list):
        values = values[0]
    return [_vector(row) for row in values]


@dataclass(frozen=True)
class RawArmPrediction:
    generation: int
    query_index: int
    applied_at_step: int
    observed_at_step: int | None
    query_qpos: list[float] | None
    actions: list[list[float]]
    play_start: int
    play_end: int
    captured_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class BlendedTarget:
    generation: int
    step: int
    query_index: int | None
    raw_action_index: int | None
    raw_target: list[float] | None
    target: list[float]
    kind: str
    captured_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class SDKCommand:
    sequence: int
    role: str
    context: dict
    requested_target: list[float]
    joint_ctrl_input_mdeg: list[int]
    frames: list[dict]
    encoded_joint_targets_mdeg: list[int | None]
    encoded_gripper_width_um: int | None
    all_sends_succeeded: bool | None
    started_at: float
    finished_at: float | None = None
    error: str | None = None
    note: str = "CAN send success is transport submission, not controller acceptance or physical arrival."


@dataclass(frozen=True)
class MeasuredFeedback:
    role: str
    observed_after_command_sequence: int | None
    qpos: list[float]
    qvel: list[float]
    joint_timestamp: float
    joint_hz: float
    gripper_timestamp: float
    gripper_hz: float
    joint_feedback_age_s: float | None
    gripper_feedback_age_s: float | None
    arm_status: dict | None
    sampled_at: float = field(default_factory=time.time)
    error: str | None = None
    joint_timestamp_advanced: bool | None = None
    gripper_timestamp_advanced: bool | None = None
    motor_drivers: dict | None = None


@dataclass
class RolloutDebugSnapshot:
    schema_version: int = 1
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    phase: str = "starting"
    active_generation: int = 0
    updated_at: float = field(default_factory=time.time)
    units: dict = field(default_factory=lambda: {
        "policy": "six joints in radians, gripper width in metres",
        "sdk_joints": "integer millidegrees after SDK limits",
        "sdk_gripper": "integer micrometres", "timestamps": "Unix seconds"})
    raw_prediction: RawArmPrediction | None = None
    blended_target: BlendedTarget | None = None
    sdk_command: SDKCommand | None = None
    last_sdk_problem: SDKCommand | None = None
    measured_feedback: MeasuredFeedback | None = None
    error: str | None = None


class DebugRecorder:
    """Bounded in-memory dataclasses plus an atomic, latest-only JSON file.

    Control/SDK threads only copy small numeric records. A separate writer
    replaces one file at <=10 Hz; there is no append-only session history.
    """
    def __init__(self, path=DEFAULT_DEBUG_FILE, *, interval=0.1):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot = RolloutDebugSnapshot()
        self._lock = threading.RLock()
        self._local = threading.local()
        self._stop = threading.Event()
        self._interval = interval
        self._sequence = 0
        self._hooks = {}
        self._writer = None
        self.flush()  # Fail before connecting the arm if the destination is unusable.
        self._writer = threading.Thread(target=self._write_loop, name="pi05-debug-writer", daemon=True)
        self._writer.start()

    def _update(self, **fields):
        with self._lock:
            for key, value in fields.items():
                setattr(self.snapshot, key, value)
            self.snapshot.updated_at = time.time()

    def set_phase(self, phase):
        self._update(phase=phase)

    def reset(self, generation):
        # Pause/reset invalidates execution state, but the last diagnostic
        # evidence must remain available to the separate printer.
        self._update(active_generation=generation, phase=f"reset_generation_{generation}")

    def begin_run(self):
        with self._lock:
            self.snapshot = RolloutDebugSnapshot(phase="preparing")

    def record_error(self, component, error):
        self._update(error=f"{component}: {type(error).__name__}: {error}")

    def prediction(self, actions, *, generation, query_index, step, play_start, play_end,
                   query_qpos=None, observed_at_step=None):
        self._update(raw_prediction=RawArmPrediction(
            generation, query_index, step, observed_at_step,
            None if query_qpos is None else _vector(query_qpos), _matrix(actions), play_start, play_end))

    def target(self, action, *, generation, step, kind="policy"):
        with self._lock:
            raw = self.snapshot.raw_prediction
            if raw is not None and raw.generation != generation:
                raw = None
            offset = None if raw is None else raw.play_start + step - raw.applied_at_step
            selected = (None if raw is None or offset is None or not 0 <= offset < raw.play_end
                        else raw.actions[offset].copy())
            record = BlendedTarget(generation, step, None if raw is None else raw.query_index,
                                   offset, selected, _vector(action), kind)
            self._update(blended_target=record, phase=kind)
        return record

    @contextmanager
    def command_scope(self, *, generation, step, kind):
        previous = getattr(self._local, "context", None)
        with self._lock:
            raw = self.snapshot.raw_prediction
            query_index = None if raw is None or raw.generation != generation else raw.query_index
        self._local.context = dict(generation=generation, step=step, kind=kind, query_index=query_index)
        try:
            yield
        finally:
            self._local.context = previous

    @contextmanager
    def capture_command(self, role, target, *, kind=None):
        target = _vector(target)
        with self._lock:
            self._sequence += 1
            sequence = self._sequence
        current = dict(sequence=sequence, role=role,
                       context=dict(getattr(self._local, "context", None) or {"kind": "hold_or_startup"}),
                       requested_target=target,
                       joint_ctrl_input_mdeg=[round(v * 180000 / math.pi) for v in target[:6]],
                       frames=[], encoded_joint_targets_mdeg=[None] * 6,
                       encoded_gripper_width_um=None, all_sends_succeeded=None,
                       started_at=time.time(), finished_at=None, error=None)
        if kind is not None:
            current["context"] = {"kind": kind}
        self._local.command = current
        try:
            yield
        except BaseException as exc:
            current["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            current["finished_at"] = time.time()
            flags = [frame["send_succeeded"] for frame in current["frames"]]
            current["all_sends_succeeded"] = (False if False in flags else
                                               True if flags and all(v is True for v in flags) else None)
            record = SDKCommand(**current)
            updates = {"sdk_command": record}
            if record.error is not None or record.all_sends_succeeded is False:
                # One bounded failure slot prevents a single failed send from
                # disappearing before the next 10 Hz file replacement.
                updates["last_sdk_problem"] = record
            self._update(**updates)
            self._local.command = None

    def attach_sdk(self, sdk, role):
        """Observe encoded payloads AFTER SDK clamping, preserving send results."""
        port = sdk._arm_can
        if role in self._hooks:
            self.detach_sdk(role)
        original = port.SendCanMessage

        def send(arbitration_id, data, *args, **kwargs):
            current = getattr(self._local, "command", None)
            wanted = current is not None and current["role"] == role and arbitration_id in (0x151, 0x155, 0x156, 0x157, 0x159)
            payload = bytes(data) if wanted else None
            result = None
            error = None
            try:
                result = original(arbitration_id, data, *args, **kwargs)
                return result
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if wanted:
                    success = getattr(getattr(port, "CAN_STATUS", None), "SEND_MESSAGE_SUCCESS", None)
                    ok = False if error else (None if success is None or result is None else result == success)
                    current["frames"].append(dict(can_id=f"0x{arbitration_id:03X}",
                        data_hex=payload.hex(), send_result=str(result), send_succeeded=ok,
                        error=error, sent_at=time.time()))
                    if len(payload) == 8:
                        if arbitration_id in (0x155, 0x156, 0x157):
                            index = (arbitration_id - 0x155) * 2
                            current["encoded_joint_targets_mdeg"][index:index + 2] = struct.unpack(">ii", payload)
                        elif arbitration_id == 0x159:
                            current["encoded_gripper_width_um"] = struct.unpack(">i", payload[:4])[0]

        port.SendCanMessage = send
        self._hooks[role] = (port, original, send)

    def detach_sdk(self, role):
        hook = self._hooks.pop(role, None)
        if hook is not None:
            port, original, replacement = hook
            if port.SendCanMessage is replacement:
                port.SendCanMessage = original

    def feedback(self, role, qpos, qvel, joint_message, gripper_message, status_message,
                 driver_message=None):
        now = time.time()
        joint_stamp = float(joint_message.time_stamp)
        gripper_stamp = float(gripper_message.time_stamp)
        with self._lock:
            command = self.snapshot.sdk_command
            previous = self.snapshot.measured_feedback
        self._update(measured_feedback=MeasuredFeedback(
            role, None if command is None else command.sequence, _vector(qpos), _vector(qvel),
            joint_stamp, float(joint_message.Hz), gripper_stamp, float(gripper_message.Hz),
            None if joint_stamp <= 0 else max(0.0, now - joint_stamp),
            None if gripper_stamp <= 0 else max(0.0, now - gripper_stamp),
            asdict(read_status(status_message, now=now)), sampled_at=now,
            joint_timestamp_advanced=None if previous is None or previous.role != role else joint_stamp > previous.joint_timestamp,
            gripper_timestamp_advanced=None if previous is None or previous.role != role else gripper_stamp > previous.gripper_timestamp,
            motor_drivers=None if driver_message is None else read_drivers(driver_message, now=now)))

    def flush(self):
        with self._lock:
            payload = asdict(self.snapshot)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(json.dumps(payload, allow_nan=False) + "\n")
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_loop(self):
        while not self._stop.wait(self._interval):
            try:
                self.flush()
            except Exception as exc:
                message = f"Debug snapshot write failed: {exc}"
                if self.snapshot.error != message:
                    print(message, file=sys.stderr, flush=True)
                self._update(error=message)

    def close(self):
        self._stop.set()
        if self._writer is not None:
            self._writer.join()
        for role in list(self._hooks):
            self.detach_sdk(role)
        self.flush()


def summarize_logs(value):
    """Compact current-action view; keep the complete raw chunk in the JSON file."""
    now = value["printed_at"]

    def action(values):
        if values is None:
            return None
        return {"joints_deg": [round(math.degrees(v), 3) for v in values[:6]],
                "gripper_mm": round(values[6] * 1000, 3) if len(values) > 6 else None}

    def age(record, key="captured_at"):
        return None if not record or record.get(key) is None else round(max(0.0, now - record[key]), 3)

    raw = value.get("raw_prediction") or {}
    blend = value.get("blended_target") or {}
    sdk = value.get("sdk_command") or {}
    feedback = value.get("measured_feedback") or {}
    status = feedback.get("arm_status") or {}
    result = {
        "snapshot": {k: value.get(k) for k in ("run_id", "phase", "active_generation", "snapshot_age_s")},
        "prediction": {k: raw.get(k) for k in ("generation", "query_index", "observed_at_step", "applied_at_step", "play_start", "play_end")},
        "raw_selected": {"index": blend.get("raw_action_index"), "action": action(blend.get("raw_target"))},
        "blended_target": {"generation": blend.get("generation"), "step": blend.get("step"),
                           "kind": blend.get("kind"), "age_s": age(blend), "action": action(blend.get("target"))},
        "sdk_command": {"sequence": sdk.get("sequence"), "context": sdk.get("context"),
                        "age_s": age(sdk, "finished_at"), "requested": action(sdk.get("requested_target")),
                        "encoded_joints_deg": [None if v is None else v / 1000 for v in sdk.get("encoded_joint_targets_mdeg", [])],
                        "encoded_gripper_mm": None if sdk.get("encoded_gripper_width_um") is None
                        else sdk["encoded_gripper_width_um"] / 1000,
                        "all_sends_succeeded": sdk.get("all_sends_succeeded"), "error": sdk.get("error")},
        "can_sends": {frame["can_id"]: frame["send_result"] for frame in sdk.get("frames", [])},
        "feedback": {"observed_after_command_sequence": feedback.get("observed_after_command_sequence"),
                     "sample_age_now_s": age(feedback, "sampled_at"), "measured": action(feedback.get("qpos")),
                     "velocity_rad_s": feedback.get("qvel"), "joint_hz": feedback.get("joint_hz"),
                     "joint_timestamp_advanced": feedback.get("joint_timestamp_advanced"),
                     "joint_age_at_capture_s": feedback.get("joint_feedback_age_s"),
                     "gripper_age_at_capture_s": feedback.get("gripper_feedback_age_s")},
        "arm_status": {k: status.get(k) for k in ("ctrl_mode", "arm_status", "mode_feed", "teach_status", "motion_status", "error_code")},
        "arm_error_flags": [k for k, active in status.get("error_status", {}).items() if active],
    }
    drivers = feedback.get("motor_drivers")
    if drivers:
        result["driver_feedback"] = {k: drivers.get(k) for k in ("time_stamp", "hz", "age_s")}
        for motor in drivers["motors"]:
            result[f"motor_{motor['joint']}"] = motor
    else:
        result["motor_drivers"] = "not captured in this snapshot"
    problem = value.get("last_sdk_problem")
    result["last_sdk_problem"] = None if problem is None else {
        "sequence": problem["sequence"], "context": problem["context"],
        "error": problem["error"], "all_sends_succeeded": problem["all_sends_succeeded"]}
    result["error"] = value.get("error")
    return result


def print_logs(source=DEFAULT_DEBUG_FILE, *, file=None, summary=False):
    """Print all four latest components from a recorder, dataclass, or JSON file."""
    if isinstance(source, DebugRecorder):
        with source._lock:
            value = asdict(source.snapshot)
    elif isinstance(source, RolloutDebugSnapshot):
        value = asdict(source)
    else:
        value = json.loads(Path(source).expanduser().read_text())
    value["printed_at"] = time.time()
    value["snapshot_age_s"] = max(0.0, value["printed_at"] - value["updated_at"])
    if summary:
        for key, record in summarize_logs(value).items():
            print(f"{key}: {json.dumps(record, allow_nan=False)}", file=file)
    else:
        print(json.dumps(value, indent=2, allow_nan=False), file=file)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default=DEFAULT_DEBUG_FILE)
    parser.add_argument("--summary", action="store_true", help="Print a compact current-action view without the full prediction chunk")
    parser.add_argument("--output", help="Export a complete JSON snapshot (or summary) directly to a file")
    args = parser.parse_args(argv)
    if args.output:
        destination = Path(args.output).expanduser().resolve()
        if destination == Path(args.file).expanduser().resolve():
            parser.error("output must differ from the live snapshot file")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w") as output:
            print_logs(args.file, file=output, summary=args.summary)
        print(f"Saved snapshot to {destination}")
    else:
        print_logs(args.file, summary=args.summary)


if __name__ == "__main__":
    main()
