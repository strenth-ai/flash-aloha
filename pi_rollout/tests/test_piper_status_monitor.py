"""Status transitions/read-only connection tests; no CAN interface is opened."""
import json
from types import SimpleNamespace
import time

import pytest

from pi_rollout import piper_status_monitor as module


def message(*, ctrl=1, arm=0, motion=0, teach=2, error=0, stamp=None):
    flags = {f"joint_{i}_angle_limit": False for i in range(1, 7)}
    flags.update({f"communication_status_joint_{i}": False for i in range(1, 7)})
    return SimpleNamespace(time_stamp=time.time() if stamp is None else stamp, Hz=200.,
                           arm_status=SimpleNamespace(ctrl_mode=ctrl, arm_status=arm, mode_feed=1,
                               teach_status=teach, motion_status=motion, trajectory_num=0,
                               err_code=error, err_status=SimpleNamespace(**flags)))


def test_copies_all_status_fields_and_detects_faults_and_recovery():
    watcher = module.StatusWatcher()
    m = message()
    sample = module.read_status(m)
    assert len(sample.error_status) == 12
    initial = watcher.check(sample, monotonic=0)
    assert initial["flags"] == [] and len(initial["changes"]) == 8
    faulty = message(ctrl=2, arm=7, teach=1, error=0x201)
    faulty.arm_status.err_status.joint_1_angle_limit = True
    faulty.arm_status.err_status.communication_status_joint_2 = True
    flags = watcher.check(module.read_status(faulty), monotonic=1)
    assert {"unexpected_control_mode", "arm_status_not_normal", "teaching_activity",
            "nonzero_error_code", "joint_1_angle_limit", "communication_status_joint_2"} <= set(flags["flags"])
    assert flags["changes"]["ctrl_mode"]["previous"]["code"] == 1
    assert flags["changes"]["ctrl_mode"]["current"]["code"] == 2
    assert sample.error_status["joint_1_angle_limit"] is False
    recovered = watcher.check(module.read_status(message()), monotonic=2)
    assert recovered["flags_changed"] and recovered["flags"] == []


def test_motion_not_reached_is_advisory_not_immediate_fault_and_stale_resets_timer():
    watcher = module.StatusWatcher(not_reached_s=5.)
    for t in (0, 1, 4):
        event = watcher.check(module.read_status(message(motion=1)), monotonic=t)
        assert event["target_not_reached"] and event["flags"] == []
    event = watcher.check(module.read_status(message(motion=1)), monotonic=6)
    assert event["flags"] == ["target_not_reached_persistent_check_motion"]
    event = watcher.check(module.read_status(message(motion=1, stamp=time.time() - 1)), monotonic=7)
    assert event["flags"] == ["status_feedback_missing_or_stale"]
    assert event["not_reached_duration_s"] is None
    event = watcher.check(module.read_status(message(motion=0)), monotonic=8)
    assert event["flags"] == []


def test_monitor_polls_and_emits_field_changes_using_only_getter():
    messages = iter([message(), message(ctrl=2), message()])
    samples = []
    slept = []
    def sleep(interval):
        slept.append(interval)
        if len(slept) == 3: raise KeyboardInterrupt
    sdk = SimpleNamespace(GetArmStatus=lambda: next(messages))
    with pytest.raises(KeyboardInterrupt):
        module.monitor(sdk, emit=lambda value, **kwargs: samples.append(json.loads(value)), sleep=sleep)
    assert len(samples) == 3
    assert samples[1]["status"]["ctrl_mode"]["code"] == 2
    assert samples[2]["flags_changed"] and samples[2]["flags"] == []


def test_main_connects_without_initialization_and_disconnects(monkeypatch):
    from vendor.piper_arm_sdk.robot import C_PiperInterface_V3  # Import class only.
    import piper_sdk
    calls = []
    class ReadOnlySDK:
        def __init__(self, **kwargs): calls.append(("construct", kwargs))
        def ConnectPort(self, **kwargs): calls.append(("connect", kwargs))
        def DisconnectPort(self, **kwargs): calls.append(("disconnect", kwargs))
    monkeypatch.setattr(piper_sdk, "C_PiperInterface_V3", ReadOnlySDK)
    def stop(*args, **kwargs): raise KeyboardInterrupt
    monkeypatch.setattr(module, "monitor", stop)
    module.main(["--can", "fake"])
    assert calls == [("construct", {"can_name": "fake"}),
                     ("connect", {"piper_init": False}),
                     ("disconnect", {"thread_timeout": 1.0})]


def test_individual_driver_bits_detect_collision_stall_disabled_and_recovery():
    now = time.time()
    motors = {}
    for i in range(1, 7):
        motors[f"motor_{i}"] = SimpleNamespace(can_id=0x260 + i, foc_status_code=0x40,
            vol=240, foc_temp=35, motor_temp=40, bus_current=1000)
    msg = SimpleNamespace(time_stamp=now, Hz=50., **motors)
    drivers = module.read_drivers(msg, now=now)
    assert drivers["motors"][0]["voltage_v"] == 24.
    assert drivers["motors"][0]["bus_current_a"] == 1.
    watcher = module.StatusWatcher()
    healthy = watcher.check(module.read_status(message(), now=now), drivers=drivers)
    assert healthy["flags"] == []
    msg.motor_2.foc_status_code = 0xD0
    msg.motor_3.foc_status_code = 0x20
    event = watcher.check(module.read_status(message(), now=now), drivers=module.read_drivers(msg, now=now))
    assert {"motor_2_collision_status", "motor_2_stall_status", "motor_3_disabled",
            "motor_3_driver_error_status"} <= set(event["flags"])
    assert event["driver_changes"]
    assert drivers["motors"][1]["status_code"] == 0x40
    for motor in motors.values():
        motor.foc_status_code = 0x40
    event = watcher.check(module.read_status(message(), now=now), drivers=module.read_drivers(msg, now=now))
    assert event["flags"] == [] and event["flags_changed"]
