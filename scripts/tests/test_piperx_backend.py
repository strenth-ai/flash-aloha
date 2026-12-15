"""PiperX backend, task config, and joint-stream unit tests (no live CAN)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from config.task_config import CONFIG_ROOT, load_task_config
from hardware.arm_factory import build_arms, normalize_hardware_config
from hardware.backends.piperx import PiperXAdapter
import scripts.piperx_joint_stream as joint_stream


def _fake_adapter_cls(*, teaching_seq=(True,)):
    seq = iter(teaching_seq)
    last_teach = teaching_seq[-1]

    def next_teach():
        nonlocal last_teach
        try:
            last_teach = next(seq)
        except StopIteration:
            pass
        return last_teach

    arm_sdk = Mock()
    arm_sdk.GetArmJointMsgs.return_value = SimpleNamespace(time_stamp=1e12)
    high_spd = SimpleNamespace(**{
        f'motor_{i}': SimpleNamespace(motor_speed=100 * i) for i in range(1, 7)
    })
    arm_sdk.GetArmHighSpdInfoMsgs.return_value = high_spd

    instance = Mock()
    instance.robot = SimpleNamespace(arm=arm_sdk)
    instance.teaching.side_effect = next_teach
    instance.get_joints.return_value = (0.1, -0.2, 0.3, -0.4, 0.5, -0.6)
    instance.get_gripper_width.return_value = 0.04
    cls = Mock(return_value=instance)
    return cls, instance, arm_sdk


def test_piperx_task_config_and_arm_factory():
    task = load_task_config(CONFIG_ROOT / 'tasks' / 'piperx_single.yaml')
    doc = task.as_dict()
    assert doc['robot']['type'] == 'piperx'
    normalized = normalize_hardware_config(doc['robot'])
    assert normalized['arms']['left']['model'] == 'PiperX'
    arms = build_arms(doc['robot'])
    assert isinstance(arms['left'], PiperXAdapter)
    assert arms['left'].describe().action_dim == 7


def test_piperx_read_state_and_submit_target(monkeypatch):
    monkeypatch.setattr('hardware.backends.piperx.time.time', lambda: 1e12 + 0.01)
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    arm.connect()
    try:
        state = arm.read_state()
        assert state.qpos == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.04])
        assert state.qvel == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0])

        target = np.array([0.0, 0.1, -0.1, 0.2, -0.2, 0.3, 0.02])
        arm.submit_target(target, interval_s=0.01)
        instance.start_joint_stream.assert_called_once_with(speed=100)
        instance.stream_joints.assert_called_once()
        instance.control_gripper.assert_called_once_with(0.02)
    finally:
        arm.close()
    instance.close.assert_called_once_with()


def test_piperx_reconnect_waits_for_first_fresh_gripper_feedback():
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    instance.get_gripper_width.side_effect = [TimeoutError('Gripper feedback is stale'), .04]
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    arm.connect()
    try:
        assert instance.get_gripper_width.call_count == 2
        instance.move_to_rest.assert_not_called()
        instance.control_gripper.assert_not_called()
    finally:
        arm.close()


def test_piperx_missing_gripper_feedback_still_fails_startup(monkeypatch):
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    instance.get_gripper_width.side_effect = TimeoutError('Gripper feedback is stale')
    ticks = iter([0., 2.])
    monkeypatch.setattr('hardware.backends.piperx.time.monotonic', lambda: next(ticks))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    with pytest.raises(TimeoutError, match='Gripper feedback is stale'):
        arm.connect()
    instance.close.assert_called_once_with()
    instance.move_to_rest.assert_not_called()


def test_piperx_teaching_mode_software_and_physical_fallback(capsys):
    cls, instance, arm_sdk = _fake_adapter_cls(teaching_seq=(False, False, True))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    arm.connect()
    try:
        assert arm.set_teaching_mode(True, timeout=2.0, poll_interval_s=0.0) is True
        arm_sdk.MotionCtrl_1.assert_called_once_with(0x00, 0x00, 0x01)
        assert arm.in_teaching_mode is True

        arm.set_teaching_mode(False, timeout=2.0)
        instance.enable_can.assert_called_once_with(timeout=2.0)
        assert arm.in_teaching_mode is False
    finally:
        arm.close()

    # Physical button prompt when software teach doesn't engage within soft_timeout_s
    cls2, _, arm_sdk2 = _fake_adapter_cls(teaching_seq=(False, False, True))
    arm2 = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls2)
    arm2.connect()
    try:
        assert arm2.set_teaching_mode(
            True, timeout=0.5, soft_timeout_s=0.0, prompt=True, poll_interval_s=0.0
        ) is True
        out = capsys.readouterr().out
        assert 'physical teach button' in out
    finally:
        arm2.close()


def test_joint_stream_emits_json_and_closes(monkeypatch):
    monkeypatch.setattr('hardware.backends.piperx.time.time', lambda: 1e12 + 0.01)
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(True, True))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    lines = []
    count = joint_stream.stream_joint_angles(
        arm,
        hz=100.0,
        enable_teach=True,
        as_json=True,
        max_samples=2,
        sleep=lambda _: None,
        emit=lambda msg, **_: lines.append(msg),
    )
    assert count == 2
    assert len(lines) == 2
    payload = json.loads(lines[0])
    assert payload['qpos'] == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.04])
    assert payload['teaching'] is True
    instance.close.assert_called_once_with()


def test_shm_writer_reader_and_staleness():
    from recording.piperx_shm import PiperXJointStreamReader, PiperXJointStreamWriter, shm_stream_available

    shm_name = 'test_piperx_shm_unit'
    now = [100.0]
    writer = PiperXJointStreamWriter('can4', 'left', name=shm_name)
    try:
        qpos = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.05]
        qvel = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.0]
        writer.write(qpos, qvel, teaching=True, timestamp=now[0])

        reader = PiperXJointStreamReader('can4', 'left', max_age_s=0.2, name=shm_name, clock=lambda: now[0])
        try:
            snap = reader.read()
            assert snap['qpos'] == pytest.approx(qpos)
            assert snap['qvel'] == pytest.approx(qvel)
            assert snap['teaching'] is True

            now[0] += 0.5
            with pytest.raises(TimeoutError, match='stale'):
                reader.read()
        finally:
            reader.close()
    finally:
        writer.close(unlink=True)
    assert shm_stream_available('can4', 'left', name=shm_name) is False


def test_record_piperx_reads_from_shm_stream(monkeypatch):
    from recording.piperx_shm import PiperXJointStreamReader, PiperXJointStreamWriter
    from recording.record_piperx import collect_take

    monkeypatch.setattr('hardware.backends.piperx.time.time', lambda: 1e12 + 0.01)
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(True, True))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    shm_name = 'test_piperx_stream_to_collector'

    # Keep SHM alive after stream_joint_angles by testing writer -> reader -> collect_take
    writer = PiperXJointStreamWriter('can4', 'left', name=shm_name)
    try:
        arm.connect()
        state = arm.read_state()
        writer.write(state.qpos, state.qvel, teaching=True)
        reader = PiperXJointStreamReader('can4', 'left', max_age_s=1.0, name=shm_name)
        try:
            samples = []
            saved = collect_take(
                reader.read, [], steps=2, dt=0.01, append=samples.append,
                sleep=lambda _: None,
            )
            assert saved == 2
            assert len(samples) == 2
            assert samples[0]['qpos'] == pytest.approx([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.04])
            assert samples[0]['commanded_action'] == pytest.approx(samples[0]['qpos'])
            assert samples[0]['capture_contract_version'] == 1
        finally:
            reader.close()
    finally:
        writer.close(unlink=True)
        arm.close()


def test_run_collect_piperx_dispatches_to_record_piperx():
    from config.run import build_plan, build_parser

    args = build_parser().parse_args(['collect', 'piperx_single'])
    plan = build_plan(args)
    assert Path(plan['command'][1]).name == 'record_piperx.py'
    assert '--task-config' in plan['command']


@pytest.mark.parametrize('source', ['camera', 'policy', 'feedback', 'command', 'watchdog', 'interrupt'])
def test_piperx_rollout_failure_commands_zero_once_without_abort(source):
    from camera_utils.camera_timing import CameraTimingError
    from hardware.runtime import HardwareRuntime
    from pi_rollout.pi05_rollout import rollout_failure_exit

    now = [10.0]
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls, clock=lambda: now[0])
    hardware = HardwareRuntime({'left': arm})
    hardware.connect()
    # Exercise watchdog expiry deterministically, without its background thread racing.
    arm._wake.set()
    arm._worker.join()
    try:
        arm.submit_target(np.zeros(7), interval_s=.01)
        error = {'camera': CameraTimingError('camera stopped'),
                 'interrupt': KeyboardInterrupt('Ctrl+C')}.get(source, RuntimeError(source))
        with pytest.raises(type(error)) as caught:
            with rollout_failure_exit(
                hardware, home_requested=lambda: pytest.fail('must not wait for h'),
            ):
                if source == 'feedback':
                    instance.get_joints.side_effect = error
                    hardware.read_state()
                elif source == 'command':
                    instance.stream_joints.side_effect = error
                    hardware.submit_target(np.zeros(7), interval_s=.01)
                elif source == 'watchdog':
                    now[0] += 2
                    arm.check_command_expiry()
                else:
                    raise error
        if source == 'watchdog':
            assert 'expired' in str(caught.value)
        else:
            assert caught.value is error
        instance.move_to_rest.assert_called_once_with()
        instance.abort.assert_not_called()
        # Later safe-stop refreshes must not issue another zero move.
        arm.submit_safe_stop(interval_s=.01)
        instance.move_to_rest.assert_called_once_with()
    finally:
        hardware.close()


def test_piperx_zero_failure_preserves_original_error_without_abort(capsys):
    from camera_utils.camera_timing import CameraTimingError
    from hardware.runtime import HardwareRuntime
    from pi_rollout.pi05_rollout import rollout_failure_exit

    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    instance.move_to_rest.side_effect = OSError('CAN disconnected')
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    hardware = HardwareRuntime({'left': arm})
    hardware.connect()
    original = CameraTimingError('camera stopped')
    try:
        with pytest.raises(CameraTimingError) as caught:
            with rollout_failure_exit(hardware, home_requested=lambda: False):
                raise original
        assert caught.value is original
        assert arm.closed
        instance.move_to_rest.assert_called_once_with()
        instance.abort.assert_not_called()
        instance.close.assert_called_once_with()
        assert 'GO_TO_ZERO failed: OSError: CAN disconnected' in capsys.readouterr().out
    finally:
        hardware.close()


def test_piperx_zero_can_be_commanded_again_after_new_motion():
    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    arm.connect()
    try:
        arm.submit_safe_stop(interval_s=.01)
        arm.submit_safe_stop(interval_s=.01)
        instance.move_to_rest.assert_called_once_with()
        arm.submit_target(np.zeros(7), interval_s=.01)
        arm.submit_safe_stop(interval_s=.01)
        assert instance.move_to_rest.call_count == 2
        instance.abort.assert_not_called()
    finally:
        arm.close()


def test_piperx_intentional_quit_does_not_command_zero():
    from hardware.runtime import HardwareRuntime
    from hardware.safe_exit import QuitRequested
    from pi_rollout.pi05_rollout import rollout_failure_exit

    cls, instance, _ = _fake_adapter_cls(teaching_seq=(False,))
    arm = PiperXAdapter('left', 'PiperX', 'can4', adapter_cls=cls)
    hardware = HardwareRuntime({'left': arm})
    hardware.connect()
    try:
        with pytest.raises(QuitRequested):
            with rollout_failure_exit(hardware, home_requested=lambda: False):
                raise QuitRequested
        instance.move_to_rest.assert_not_called()
        instance.abort.assert_not_called()
    finally:
        hardware.close()


def test_rollout_other_backends_keep_existing_damping_exit(monkeypatch):
    from contextlib import contextmanager
    from hardware import safe_exit
    from pi_rollout.pi05_rollout import rollout_failure_exit

    requested = lambda: False
    events = []

    @contextmanager
    def damping(make_target, *, home_requested):
        assert home_requested is requested
        events.append('damping')
        yield

    arm = SimpleNamespace(describe=lambda: SimpleNamespace(backend='arx'))
    hardware = SimpleNamespace(arms={'left': arm})
    monkeypatch.setattr(safe_exit, 'damping_exit', damping)
    with rollout_failure_exit(hardware, home_requested=requested):
        events.append('run')
    assert events == ['damping', 'run']
