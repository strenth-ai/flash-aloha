"""Action-chain diagnostics with synthetic policies and a fake CAN transport only."""
from enum import Enum
import io
import json
import math
import struct
import time
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from pi_rollout.debug_snapshot import DebugRecorder, print_logs


def status_message(stamp=100.0):
    flags = {f"joint_{i}_angle_limit": False for i in range(1, 7)}
    flags.update({f"communication_status_joint_{i}": False for i in range(1, 7)})
    return SimpleNamespace(time_stamp=stamp, Hz=200.0, arm_status=SimpleNamespace(
        ctrl_mode=1, arm_status=0, mode_feed=1, teach_status=2, motion_status=1,
        trajectory_num=0, err_code=0, err_status=SimpleNamespace(**flags)))


def test_latest_snapshot_indices_copying_pause_and_print(tmp_path):
    path = tmp_path / "latest.json"
    recorder = DebugRecorder(path, interval=60)
    try:
        raw = np.arange(350, dtype=np.float32).reshape(1, 50, 7)
        recorder.prediction(raw, generation=4, query_index=8, step=200,
                            play_start=25, play_end=50, query_qpos=np.zeros(7), observed_at_step=175)
        raw[:] = -1  # The dataclass must own its copy.
        for step in range(200, 225):
            recorder.target(np.ones(7) * step, generation=4, step=step)
            recorder.flush()
            data = json.loads(path.read_text())
            assert data["blended_target"]["step"] == step
            assert data["blended_target"]["raw_action_index"] == 25 + step - 200
        assert data["blended_target"]["raw_target"] == list(range(343, 350))
        assert data["raw_prediction"]["query_qpos"] == [0.] * 7
        assert data["sdk_command"] is None and data["measured_feedback"] is None
        recorder.reset(5)
        assert recorder.snapshot.raw_prediction.query_index == 8  # Pause preserves evidence.
        assert recorder.snapshot.blended_target.step == 224
        output = io.StringIO()
        print_logs(recorder, file=output)
        assert json.loads(output.getvalue())["active_generation"] == 5
        assert len(path.read_bytes()) < 20000
        assert sorted(p.name for p in tmp_path.iterdir()) == ["latest.json"]
        old_id = recorder.snapshot.run_id
        recorder.begin_run()
        assert recorder.snapshot.run_id != old_id and recorder.snapshot.raw_prediction is None
    finally:
        recorder.close()


def test_background_writer_replaces_latest_complete_json(tmp_path):
    path = tmp_path / "latest.json"
    recorder = DebugRecorder(path, interval=.005)
    try:
        recorder.target([.1] * 7, generation=1, step=42)
        deadline = time.monotonic() + 1
        while True:
            data = json.loads(path.read_text())
            if data["blended_target"] is not None:
                assert data["blended_target"]["step"] == 42
                break
            assert time.monotonic() < deadline
            time.sleep(.005)
    finally:
        recorder.close()
    assert [p.name for p in tmp_path.iterdir()] == ["latest.json"]


def test_compact_printer_and_file_export_preserve_complete_snapshot(tmp_path):
    from pi_rollout import debug_snapshot as module
    source = tmp_path / "latest.json"
    destination = tmp_path / "capture.json"
    recorder = DebugRecorder(source, interval=60)
    try:
        recorder.prediction(np.zeros((1, 50, 7)), generation=1, query_index=0, step=0,
                            play_start=0, play_end=25)
        recorder.target([math.pi / 2] * 6 + [.026], generation=1, step=0)
        recorder.flush()
        output = io.StringIO()
        print_logs(source, file=output, summary=True)
        records = {key: json.loads(value) for key, value in
                   (line.split(": ", 1) for line in output.getvalue().splitlines())}
        assert records["blended_target"]["action"] == {"joints_deg": [90.] * 6, "gripper_mm": 26.}
        assert len(output.getvalue().splitlines()) < 25
        module.main(["--file", str(source), "--output", str(destination)])
        exported = json.loads(destination.read_text())
        assert len(exported["raw_prediction"]["actions"]) == 50
        assert json.loads(source.read_text())["raw_prediction"] == exported["raw_prediction"]
        with pytest.raises(SystemExit):
            module.main(["--file", str(source), "--output", str(source)])
        assert len(json.loads(source.read_text())["raw_prediction"]["actions"]) == 50
    finally:
        recorder.close()


def test_summary_distinguishes_old_feedback_from_fresh_snapshot():
    from pi_rollout.debug_snapshot import summarize_logs
    value = {"printed_at": 100., "snapshot_age_s": .01, "phase": "paused_hold",
             "measured_feedback": {"sampled_at": 80., "qpos": [0.] * 7,
                                   "joint_feedback_age_s": .002}}
    summary = summarize_logs(value)
    assert summary["feedback"]["sample_age_now_s"] == 20.
    assert summary["feedback"]["joint_age_at_capture_s"] == .002


class FakePort:
    class CAN_STATUS(Enum):
        SEND_MESSAGE_SUCCESS = 1
        SEND_MESSAGE_FAILED = 2

    def __init__(self, fail_id=None):
        self.fail_id = fail_id
        self.sent = []

    def SendCanMessage(self, arbitration_id, data):
        self.sent.append((arbitration_id, bytes(data)))
        return (self.CAN_STATUS.SEND_MESSAGE_FAILED if arbitration_id == self.fail_id
                else self.CAN_STATUS.SEND_MESSAGE_SUCCESS)


def fake_sdk(monkeypatch, *, fail_id=None):
    # SDK construction with can_auto_init=False never opens a CAN socket.
    from vendor.piper_arm_sdk.robot import C_PiperInterface_V3
    sdk = C_PiperInterface_V3(can_name=f"debug-test-{uuid.uuid4().hex}",
                             can_auto_init=False, judge_flag=False)
    sdk._arm_can = FakePort(fail_id)
    # Deliberately narrow SDK-side limits: distinguish method arguments from
    # the encoded targets emitted by the real JointCtrl and protocol encoder.
    monkeypatch.setattr(sdk, "_CalJointSDKLimit", lambda value, name: max(-10000, min(10000, value)))
    return sdk


@pytest.mark.parametrize("fail_id", [None, 0x156])
def test_real_sdk_encoded_targets_after_limits_and_send_results(monkeypatch, tmp_path, fail_id):
    sdk = fake_sdk(monkeypatch, fail_id=fail_id)
    original = sdk._arm_can.SendCanMessage
    recorder = DebugRecorder(tmp_path / "latest.json", interval=60)
    target = [math.radians(x) for x in (20, -30, 1, 2, 3, 4)] + [.026]
    try:
        recorder.attach_sdk(sdk, "left")
        with recorder.command_scope(generation=2, step=10, kind="policy"):
            with recorder.capture_command("left", target):
                sdk.JointCtrl(20000, -30000, 1000, 2000, 3000, 4000)
                sdk.GripperCtrl(26000, 1000, 1, 0)
        command = recorder.snapshot.sdk_command
        assert command.joint_ctrl_input_mdeg == [20000, -30000, 1000, 2000, 3000, 4000]
        assert command.encoded_joint_targets_mdeg == [10000, -10000, 1000, 2000, 3000, 4000]
        assert command.encoded_gripper_width_um == 26000
        assert command.context["step"] == 10
        assert command.all_sends_succeeded is (fail_id is None)
        assert [f["can_id"] for f in command.frames] == ["0x155", "0x156", "0x157", "0x159"]
        assert bytes.fromhex(command.frames[0]["data_hex"]) == struct.pack(">ii", 10000, -10000)
        assert len(sdk._arm_can.sent) == 4  # No duplicated or extra writes.
        if fail_id is not None:
            failed_sequence = command.sequence
            sdk._arm_can.fail_id = None
            with recorder.capture_command("left", target):
                sdk.JointCtrl(20000, -30000, 1000, 2000, 3000, 4000)
                sdk.GripperCtrl(26000, 1000, 1, 0)
            assert recorder.snapshot.sdk_command.all_sends_succeeded is True
            assert recorder.snapshot.last_sdk_problem.sequence == failed_sequence
    finally:
        recorder.close()
    assert sdk._arm_can.SendCanMessage == original


def test_sdk_exception_is_preserved_and_recorded(tmp_path):
    def broken_send(*args, **kwargs):
        raise OSError("fake send failure")
    sdk = SimpleNamespace(_arm_can=SimpleNamespace(SendCanMessage=broken_send))
    recorder = DebugRecorder(tmp_path / "latest.json", interval=60)
    try:
        recorder.attach_sdk(sdk, "left")
        with pytest.raises(OSError, match="fake send failure"):
            with recorder.capture_command("left", [0.] * 7):
                sdk._arm_can.SendCanMessage(0x155, bytes(8))
        assert recorder.snapshot.sdk_command.all_sends_succeeded is False
        assert "fake send failure" in recorder.snapshot.sdk_command.error
    finally:
        recorder.close()


def test_backend_records_all_four_stages_and_feedback_freshness(monkeypatch, tmp_path):
    import time
    from hardware.backends.piperx import PiperXAdapter

    sdk = fake_sdk(monkeypatch)
    stamp = [time.time()]
    joint = SimpleNamespace(time_stamp=stamp[0], Hz=200.)
    grip = SimpleNamespace(time_stamp=stamp[0], Hz=200.)
    monkeypatch.setattr(sdk, "GetArmJointMsgs", lambda: joint)
    monkeypatch.setattr(sdk, "GetArmGripperMsgs", lambda: grip)
    monkeypatch.setattr(sdk, "GetArmStatus", lambda: status_message(stamp[0]))

    class Adapter:
        def __init__(self, **kwargs):
            self.robot = SimpleNamespace(arm=sdk)

        def get_gripper_width(self):
            return .026

        def teaching(self):
            return False

        def get_joints(self):
            return (0.,) * 6

        def start_joint_stream(self, **kwargs):
            sdk.MotionCtrl_2(1, 1, 100, 0)

        def stream_joints(self, values):
            sdk.JointCtrl(*(round(v * 180000 / math.pi) for v in values))

        def control_gripper(self, width):
            sdk.GripperCtrl(round(width * 1e6), 1000, 1, 0)

        def close(self):
            pass

    recorder = DebugRecorder(tmp_path / "latest.json", interval=60)
    arm = PiperXAdapter("left", "PiperX", "fake", adapter_cls=Adapter, command_timeout_s=10.)
    target = np.array([.01] * 6 + [.026])
    try:
        arm.set_debug_recorder(recorder)
        arm.connect()
        recorder.prediction(np.broadcast_to(target, (1, 50, 7)), generation=1, query_index=3,
                            step=25, play_start=25, play_end=50)
        recorder.target(target, generation=1, step=25)
        with recorder.command_scope(generation=1, step=25, kind="policy"):
            arm.submit_target(target, interval_s=1 / 60)
        arm.read_state()
        assert recorder.snapshot.raw_prediction.query_index == 3
        assert recorder.snapshot.blended_target.raw_action_index == 25
        assert recorder.snapshot.sdk_command.encoded_gripper_width_um == 26000
        feedback = recorder.snapshot.measured_feedback
        assert feedback.qpos[-1] == .026 and feedback.arm_status["ctrl_mode"]["code"] == 1
        assert feedback.observed_after_command_sequence == recorder.snapshot.sdk_command.sequence
        arm.read_state()
        assert recorder.snapshot.measured_feedback.joint_timestamp_advanced is False
        joint.time_stamp += .001
        arm.read_state()
        assert recorder.snapshot.measured_feedback.joint_timestamp_advanced is True
    finally:
        arm.close()
        recorder.close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_session_debug_raw_indices_match_executed_actions(monkeypatch, tmp_path, asynchronous):
    from inference import policy_chunks
    from inference.policy_transport import TimingStats
    from pi_rollout.pi05_rollout import SmoothedPolicySession

    def actions(query):
        return np.broadcast_to((query * 100 + np.arange(50))[None, :, None], (1, 50, 7)).copy()

    class Worker:
        def __init__(self, **kwargs):
            self.request = None
        def start(self): pass
        def stop(self, **kwargs): pass
        def reset(self): self.request = None
        def has_work_pending(self): return self.request is not None
        def raise_if_failed(self): pass
        def submit(self, **kwargs): self.request = kwargs
        def poll_result(self):
            if self.request is None: return None
            request, self.request = self.request, None
            return dict(request, action_chunk=actions(request["query_index"]),
                        query_qpos=request["qpos"], latency_s=.01, query_timing={})

    monkeypatch.setattr(policy_chunks, "AsyncOpenPIQueryWorker", Worker)
    recorder = DebugRecorder(tmp_path / "latest.json", interval=60)
    args = SimpleNamespace(async_inference=asynchronous, fps=60, query_frequency=25,
                           async_prefetch_steps=25, rtc=False, inference_timeout_ms=667,
                           _debug_recorder=recorder)
    runtime = SimpleNamespace(args=args, client=None, horizon=50,
                              timing=TimingStats(enabled=False, interval=1),
                              rtc_metadata=lambda prefix: {},
                              query=lambda *a, query_index, **k: (actions(query_index), {}, (1, 50, 7)))
    session = SmoothedPolicySession(runtime)
    try:
        for _ in range(110):
            action = session.tick(lambda: SimpleNamespace(qpos=np.zeros(7), images={}), "test")
            if action is None: continue
            recorder.target(action[0], generation=session.generation, step=session.step)
            raw = recorder.snapshot.raw_prediction
            target = recorder.snapshot.blended_target
            assert target.raw_target == [raw.query_index * 100 + target.raw_action_index] * 7
            assert target.target == action[0].tolist()
            if raw.query_index:
                assert raw.play_start == (25 if asynchronous else 0)
            session.committed(action[0])
        assert session.queries >= 4
    finally:
        session.close()
        recorder.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_debug_cli_wires_recorder_without_model_or_hardware(monkeypatch, tmp_path, enabled):
    from pi_rollout import pi05_rollout
    path = tmp_path / "cli-latest.json"
    argv = ["pi05_rollout.py", "--debug-file", str(path), "--dry-run"]
    if enabled:
        argv.append("--debug")
    monkeypatch.setattr("sys.argv", argv)
    def fake_run(args):
        assert args.debug is enabled
        if enabled:
            assert args._debug_recorder.path == path
            args._debug_recorder.set_phase("fake_dry_run")
        else:
            assert not hasattr(args, "_debug_recorder")
    monkeypatch.setattr(pi05_rollout, "run_dry_run", fake_run)
    assert pi05_rollout.main() == 0
    assert path.exists() is enabled
    if enabled:
        assert json.loads(path.read_text())["phase"] == "fake_dry_run"
