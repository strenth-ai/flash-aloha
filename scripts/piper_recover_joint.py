#!/usr/bin/env python3
"""Clear one enabled Piper driver's collision/error flags using pip piper_sdk.

Before running: mechanically support the arm and stop other command publishers.
Clearing a fault may resume motion. The measured-position target below is a
request, not a firmware guarantee that a pending trajectory has been cancelled.
No homing, motor enable/disable, reset, calibration or gripper commands are sent.

Example: python scripts/piper_recover_joint.py --can can4 --joint 2
Requires the V3 API (checked against PyPI piper_sdk==0.7.0a1).
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import math
import sys
import time


STATUS_ID = 0x2A1
JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
DRIVER_IDS = tuple(range(0x261, 0x267))
REQUIRED_IDS = (STATUS_ID, *JOINT_IDS, *DRIVER_IDS)
COMMAND_IDS = {0x150, 0x151, 0x152, 0x155, 0x156, 0x157, 0x159, 0x15A}
MAX_AGE = 0.5


class FeedbackReader:
    """Feed the SDK parser with bounded receives and track each frame's age.

The legacy SDK's low-speed getter has one timestamp shared by six motors.
With its reader threads disabled, this receiver can verify every motor updates.
The bus is opened by piper_sdk; all decoding and commands use its V3 interface.
"""

    def __init__(self, sdk):
        self.sdk = sdk
        port = sdk.GetCanBus()
        self.bus = port.recv_bus
        if self.bus is None:
            raise RuntimeError("SDK did not open the CAN bus")
        self.seen = {}
        # Legacy SDK motion methods log failed sends without raising. Abort before
        # clearing a fault if any of the measured-position frames could not send.
        send = port.SendCanMessage

        def checked_send(can_id, data):
            result = send(can_id, data)
            if result is not port.CAN_STATUS.SEND_MESSAGE_SUCCESS:
                raise RuntimeError(f"CAN send failed for {hex(can_id)}: {result}")
            return result

        port.SendCanMessage = checked_send

    def wait(self, ids, *, after, timeout):
        deadline = time.monotonic() + timeout
        while True:
            now = time.time()
            missing = [can_id for can_id in ids
                       if not (after < self.seen.get(can_id, 0) <= now
                               and now - self.seen[can_id] < MAX_AGE)]
            if not missing:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Missing fresh CAN feedback: "
                                   + ", ".join(hex(x) for x in missing))
            frame = self.bus.recv(timeout=min(0.05, remaining))
            if frame is None or frame.is_error_frame or frame.is_remote_frame:
                continue
            if frame.is_extended_id or len(frame.data) != 8:
                continue
            stamp = float(frame.timestamp)
            if not (after < stamp <= time.time() and time.time() - stamp < MAX_AGE):
                continue
            if frame.arbitration_id in COMMAND_IDS:
                raise RuntimeError("Another motion-command publisher is active; stop it first")
            self.sdk.ParseCANFrame(frame)
            self.seen[frame.arbitration_id] = stamp


def driver_codes(sdk):
    feedback = sdk.GetArmLowSpdInfoMsgs()
    motors = [getattr(feedback, f"motor_{i}") for i in range(1, 7)]
    if any(int(m.can_id) != 0x261 + i for i, m in enumerate(motors)):
        raise RuntimeError("Incomplete motor-driver feedback")
    return [int(m.foc_status_code) for m in motors]


def check_arm(sdk):
    s = sdk.GetArmStatus().arm_status
    if (int(s.ctrl_mode), int(s.arm_status), int(s.mode_feed)) != (1, 0, 1):
        raise RuntimeError(f"Requires CAN_CTRL / NORMAL / MOVE_J; got {s}")
    if int(s.teach_status) not in (0, 2) or int(s.err_code) != 0:
        raise RuntimeError(f"Teaching activity or arm error remains: {s}")


def recover_joint(sdk, *, joint=2, timeout=5.0, observe=2.0, emit=print):
    reader = FeedbackReader(sdk)
    reader.wait(REQUIRED_IDS, after=time.time(), timeout=timeout)
    check_arm(sdk)
    before = driver_codes(sdk)
    emit("Before: " + " ".join(f"J{i}=0x{code:02x}" for i, code in enumerate(before, 1)))
    if any(code != 0x40 for i, code in enumerate(before, 1) if i != joint):
        raise RuntimeError("Another driver is faulty or disabled; no recovery sent")
    if before[joint - 1] == 0x40:
        emit(f"J{joint} already reports 0x40; no recovery sent")
        return
    if before[joint - 1] != 0x70:
        raise RuntimeError(f"Requires enabled J{joint}=0x70; no recovery sent")

    measured = sdk.GetArmJointMsgs().joint_state
    hold = tuple(int(getattr(measured, f"joint_{i}")) for i in range(1, 7))
    emit("Requesting measured-pose hold (degrees): "
         + str([round(q / 1000, 3) for q in hold]))
    requested_at = time.time()
    sdk.JointCtrl(*hold)
    # Receive another complete feedback set before clearing; do not change modes.
    reader.wait(REQUIRED_IDS, after=requested_at, timeout=timeout)
    check_arm(sdk)
    if driver_codes(sdk) != before:
        raise RuntimeError("Driver state changed before recovery; no error clear sent")
    current = sdk.GetArmJointMsgs().joint_state
    if any(abs(int(getattr(current, f"joint_{i}")) - q) > 1000
           for i, q in enumerate(hold, 1)):
        raise RuntimeError("Arm moved more than 1 degree; no error clear sent")

    cleared_at = time.time()
    sdk.JointConfig(joint_num=joint, set_zero=0,
                    acc_param_is_effective=0, max_joint_acc=0x7FFF,
                    clear_err=0xAE)
    emit(f"Sent J{joint} error clear once; observing feedback")
    deadline = time.monotonic() + timeout
    stable_since = None
    previous = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Driver faults did not remain cleared; no retry/reset sent")
        reader.wait(REQUIRED_IDS, after=cleared_at, timeout=remaining)
        check_arm(sdk)
        codes = driver_codes(sdk)
        if codes != previous:
            emit("After:  " + " ".join(f"J{i}=0x{code:02x}"
                                       for i, code in enumerate(codes, 1)))
            previous = codes
        if any(code != 0x40 for i, code in enumerate(codes, 1) if i != joint):
            raise RuntimeError("Another driver became faulty or disabled")
        if codes[joint - 1] not in (0x40, 0x70):
            raise RuntimeError(f"Unexpected J{joint} state 0x{codes[joint - 1]:02x}")
        if codes[joint - 1] == 0x40:
            stable_since = time.monotonic() if stable_since is None else stable_since
            if time.monotonic() - stable_since >= observe:
                emit(f"All six drivers stayed at 0x40 for {observe:g}s; CAN/NORMAL/MOVE_J confirmed")
                emit("Fault flags cleared. Root cause and motion capability remain unverified.")
                return
        elif stable_since is not None:
            raise RuntimeError(f"J{joint} fault returned after clearing; no retry/reset sent")
        # Require another actual frame from every joint and driver on each pass.
        cleared_at = time.time()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--can", default="can4", help="Already configured SocketCAN interface")
    parser.add_argument("--joint", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--observe", type=float, default=2.0)
    args = parser.parse_args(argv)
    if not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.observe)):
        parser.error("--timeout and --observe must be finite and positive")
    if args.timeout <= args.observe:
        parser.error("--timeout must exceed --observe")

    import piper_sdk
    from piper_sdk import C_PiperInterface_V3

    print(f"piper_sdk {version('piper_sdk')}: {piper_sdk.__file__}", flush=True)
    print("Recovery may resume motion. Support the arm and stop other command publishers.", flush=True)
    sdk = C_PiperInterface_V3(can_name=args.can)
    try:
        # Receive with bounded waits and track timestamps for every motor/frame.
        sdk.ConnectPort(piper_init=False, start_thread=False)
        recover_joint(sdk, joint=args.joint, timeout=args.timeout, observe=args.observe)
    except (RuntimeError, TimeoutError) as exc:
        print(f"Recovery stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; no disable or reset sent", file=sys.stderr)
        return 130
    finally:
        sdk.DisconnectPort()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
