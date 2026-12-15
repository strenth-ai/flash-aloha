#!/usr/bin/env python3
"""Read-only Piper status watcher. Never enables, homes, recovers or moves the arm."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
import time


def _enum(value) -> dict:
    return {"code": int(value), "name": getattr(value, "name", str(value))}


@dataclass(frozen=True)
class PiperStatus:
    sampled_at: float
    time_stamp: float
    hz: float
    age_s: float | None
    ctrl_mode: dict
    arm_status: dict
    mode_feed: dict
    teach_status: dict
    motion_status: dict
    trajectory_num: int
    error_code: int
    error_status: dict[str, bool] = field(default_factory=dict)


def read_status(message, *, now=None) -> PiperStatus:
    """Copy all GetArmStatus fields; never retain the SDK's mutable message."""
    now = time.time() if now is None else now
    status = message.arm_status
    stamp = float(message.time_stamp)
    flags = {f"joint_{i}_angle_limit": bool(getattr(status.err_status, f"joint_{i}_angle_limit"))
             for i in range(1, 7)}
    flags.update({f"communication_status_joint_{i}": bool(
        getattr(status.err_status, f"communication_status_joint_{i}")) for i in range(1, 7)})
    hz = float(message.Hz)
    return PiperStatus(now, stamp, hz if math.isfinite(hz) else 0.0,
                       max(0.0, now - stamp) if stamp > 0 else None,
                       *(_enum(getattr(status, name)) for name in
                         ("ctrl_mode", "arm_status", "mode_feed", "teach_status", "motion_status")),
                       int(status.trajectory_num), int(status.err_code), flags)


def read_drivers(message, *, now=None) -> dict:
    """Copy cached low-speed drive feedback, including the individual fault bits."""
    now = time.time() if now is None else now
    stamp = float(message.time_stamp)
    names = ("voltage_too_low", "motor_overheating", "driver_overcurrent", "driver_overheating",
             "collision_status", "driver_error_status", "driver_enable_status", "stall_status")
    motors = []
    for i in range(1, 7):
        motor = getattr(message, f"motor_{i}")
        code = int(motor.foc_status_code)
        motors.append({"joint": i, "can_id": int(motor.can_id),
                       "valid": stamp > 0 and int(motor.can_id) == 0x260 + i,
                       "status_code": code,
                       "flags": {name: bool(code & (1 << bit)) for bit, name in enumerate(names)},
                       "voltage_v": float(motor.vol) * .1,
                       "driver_temperature_c": float(motor.foc_temp),
                       "motor_temperature_c": float(motor.motor_temp),
                       "bus_current_a": float(motor.bus_current) * .001})
    return {"time_stamp": stamp, "hz": float(message.Hz),
            "age_s": None if stamp <= 0 else max(0.0, now - stamp), "motors": motors}


class StatusWatcher:
    """Report transitions and persistent conditions without treating travel as a fault."""
    def __init__(self, *, expected_ctrl_mode=1, stale_s=0.5, not_reached_s=5.0):
        self.expected_ctrl_mode = expected_ctrl_mode
        self.stale_s = stale_s
        self.not_reached_s = not_reached_s
        self.previous = None
        self.not_reached_since = None
        self.active_flags = []
        self.previous_drivers = None

    def check(self, sample: PiperStatus, *, monotonic=None, drivers=None) -> dict:
        tick = time.monotonic() if monotonic is None else monotonic
        values = asdict(sample)
        keys = ("ctrl_mode", "arm_status", "mode_feed", "teach_status", "motion_status",
                "trajectory_num", "error_code", "error_status")
        changes = {key: {"previous": None if self.previous is None else self.previous[key],
                         "current": values[key]}
                   for key in keys if self.previous is None or values[key] != self.previous[key]}
        flags = []
        if sample.age_s is None or sample.age_s > self.stale_s:
            flags.append("status_feedback_missing_or_stale")
        if sample.age_s is not None and sample.hz <= 0:
            flags.append("status_feedback_hz_zero")
        if self.expected_ctrl_mode is not None and sample.ctrl_mode["code"] != self.expected_ctrl_mode:
            flags.append("unexpected_control_mode")
        if sample.arm_status["code"] != 0:
            flags.append("arm_status_not_normal")
        if sample.error_code:
            flags.append("nonzero_error_code")
        flags.extend(key for key, active in sample.error_status.items() if active)
        if sample.teach_status["code"] not in (0, 2):
            flags.append("teaching_activity")
        # SDK calls 0x01 REACH_TARGET_POS_FAILED, but documents it as NOT YET
        # reached. It is expected during travel/streaming, not proof of a fault.
        not_reached = sample.motion_status["code"] == 1
        fresh = sample.age_s is not None and sample.age_s <= self.stale_s
        if not_reached and fresh:
            if self.not_reached_since is None:
                self.not_reached_since = tick
            if self.not_reached_s > 0 and tick - self.not_reached_since >= self.not_reached_s:
                flags.append("target_not_reached_persistent_check_motion")
        else:
            self.not_reached_since = None
        if sample.motion_status["code"] not in (0, 1):
            flags.append("unknown_motion_status")
        driver_changes = {}
        if drivers is not None:
            signature = [(m["joint"], m["valid"], m["status_code"]) for m in drivers["motors"]]
            if signature != self.previous_drivers:
                driver_changes = {"previous": self.previous_drivers, "current": signature}
            self.previous_drivers = signature
            if drivers["age_s"] is None or drivers["age_s"] > self.stale_s:
                flags.append("motor_driver_feedback_missing_or_stale")
            else:
                for motor in drivers["motors"]:
                    prefix = f"motor_{motor['joint']}_"
                    if not motor["valid"]:
                        flags.append(prefix + "feedback_missing")
                        continue
                    for name, active in motor["flags"].items():
                        if name == "driver_enable_status":
                            if not active:
                                flags.append(prefix + "disabled")
                        elif active:
                            flags.append(prefix + name)
        previous_flags = self.active_flags
        self.previous = values
        self.active_flags = flags
        return {"sampled_at": sample.sampled_at, "status": values, "changes": changes,
                "flags": flags, "flags_changed": flags != previous_flags,
                "target_not_reached": not_reached,
                "motor_drivers": drivers, "driver_changes": driver_changes,
                "not_reached_duration_s": None if self.not_reached_since is None
                else round(tick - self.not_reached_since, 3),
                "motion_note": "Not yet reached can be normal during movement or streaming."}


def monitor(sdk, *, interval=0.1, heartbeat=5.0, watcher=None, emit=print, sleep=time.sleep):
    """Poll an already-connected SDK. Only calls its read-only status getter."""
    watcher = watcher or StatusWatcher()
    last_print = -math.inf
    while True:
        now = time.monotonic()
        status = read_status(sdk.GetArmStatus())
        drivers = read_drivers(sdk.GetArmLowSpdInfoMsgs()) if hasattr(sdk, "GetArmLowSpdInfoMsgs") else None
        event = watcher.check(status, monotonic=now, drivers=drivers)
        changed = event["changes"] or event["driver_changes"] or event["flags_changed"]
        if changed or now - last_print >= heartbeat:
            event["event"] = "change" if changed else "heartbeat"
            emit(json.dumps(event, allow_nan=False), flush=True)
            last_print = now
        sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can", default="can4")
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument("--heartbeat", type=float, default=5.0)
    parser.add_argument("--stale-seconds", type=float, default=0.5)
    parser.add_argument("--not-reached-seconds", type=float, default=5.0,
                        help="Warn after persistent not-reached status; 0 disables this advisory")
    parser.add_argument("--expected-ctrl-mode", default="1",
                        help="Expected numeric mode (default 1 = CAN_CTRL), or 'any'")
    args = parser.parse_args(argv)
    if any(not math.isfinite(x) or x <= 0 for x in
           (args.interval, args.heartbeat, args.stale_seconds)):
        parser.error("interval, heartbeat and stale-seconds must be finite and positive")
    if not math.isfinite(args.not_reached_seconds) or args.not_reached_seconds < 0:
        parser.error("not-reached-seconds must be finite and nonnegative")
    try:
        expected = None if args.expected_ctrl_mode == "any" else int(args.expected_ctrl_mode, 0)
    except ValueError:
        parser.error("expected-ctrl-mode must be an integer or 'any'")
    root = Path(__file__).resolve().parents[1] / "vendor" / "piper_sdk"
    sys.path.insert(0, str(root))
    from piper_sdk import C_PiperInterface_V3

    sdk = C_PiperInterface_V3(can_name=args.can)
    try:
        sdk.ConnectPort(piper_init=False)
        monitor(sdk, interval=args.interval, heartbeat=args.heartbeat,
                watcher=StatusWatcher(expected_ctrl_mode=expected, stale_s=args.stale_seconds,
                                      not_reached_s=args.not_reached_seconds))
    except KeyboardInterrupt:
        pass
    finally:
        sdk.DisconnectPort(thread_timeout=1.0)


if __name__ == "__main__":
    main()
