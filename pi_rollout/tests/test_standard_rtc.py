"""Exercise the real LeRobot RTC engine with synthetic predictions; no hardware."""
import json
from contextlib import nullcontext
from queue import Queue
from threading import Semaphore
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.inference import RTCInferenceConfig, RTCInferenceEngine
from lerobot.policies.pretrained import PreTrainedPolicy

from pi_rollout import standard_rtc


class Pipeline:
    steps = ()

    def __call__(self, value):
        return value

    def reset(self):
        pass


class Policy:
    chunk_inference_spec = PreTrainedPolicy.chunk_inference_spec
    drop_queued_actions = PreTrainedPolicy.drop_queued_actions
    _action_queue_attrs = PreTrainedPolicy._action_queue_attrs

    def __init__(self):
        self.config = SimpleNamespace(
            n_obs_steps=1, chunk_size=50, n_action_steps=50, rtc_training_max_delay=0,
            action_feature=PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        )
        self.release = Semaphore(0)
        self.calls = []

    def supports_rtc(self):
        return True

    def reset(self):
        pass

    def predict_action_chunk(self, batch, *, inference_delay=0, prev_chunk_left_over=None):
        assert not torch.is_inference_mode_enabled()
        self.calls.append((batch, inference_delay, prev_chunk_left_over))
        index = len(self.calls) - 1
        assert self.release.acquire(timeout=3)
        return (100 * index + torch.arange(50, dtype=torch.float32))[None, :, None].expand(1, 50, 7).clone()


def wait_for(predicate):
    deadline = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < deadline, "RTC did not reach expected state"
        time.sleep(0.002)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr("utils.masking.Masker", lambda *args: SimpleNamespace(mask=lambda images, qpos: (images, qpos)))
    policy = Policy()
    runtime = SimpleNamespace(
        policy=policy, preprocessor=Pipeline(), postprocessor=Pipeline(),
        reset=lambda: None, cameras=["video_overhead", "video_left"],
        args=SimpleNamespace(
            rtc_engine_config=RTCInferenceConfig(queue_threshold=50),
            masking_strategy="end_effector", masking_config="unused.yaml",
            prompt="pick up the blue box", fps=60, device="cpu",
        ),
    )
    instance = standard_rtc.StandardRTCSession(runtime)
    instance.start()
    yield instance, policy
    policy.release.release(20)
    instance.close()


def observation():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[0, 0] = [10, 20, 30]
    return SimpleNamespace(
        qpos=np.arange(7, dtype=np.float32), qvel=np.arange(7, dtype=np.float32) + 10,
        robot_timestamp=time.monotonic(), images={"video_overhead": image, "video_left": image},
    )


@pytest.mark.parametrize("progress", [3, 7])
def test_native_rtc_uses_actual_progress_without_fixed_overlap_or_blending(session, progress):
    current, policy = session
    assert type(current.engine) is RTCInferenceEngine
    assert not current.interpolator.enabled
    current.resume()
    sent, holds = [], []

    def tick():
        return current.tick(observation(), send=lambda action: sent.append(action.clone()), hold=lambda: holds.append(True))

    assert tick() is None
    wait_for(lambda: len(policy.calls) == 1)
    policy.release.release()
    wait_for(lambda: len(policy.calls) == 2)  # Second prediction is pending while old actions run.
    for _ in range(progress):
        assert tick() is not None
        time.sleep(1 / 60)
    torch.testing.assert_close(torch.stack(sent)[:, 0], torch.arange(progress, dtype=torch.float32))
    policy.release.release()
    wait_for(lambda: current.engine.action_queue.get_left_over()[0, 0].item() >= 100)
    target = tick()
    # Exactly the actually consumed prefix is skipped, rather than the old fixed 20.
    torch.testing.assert_close(target, torch.full((7,), 100.0 + progress))
    assert current.engine._runtime.last_accept["trimmed_actions"] == progress
    assert current.engine._runtime.last_accept["blended_steps"] == 0
    batch, _, _ = policy.calls[0]
    torch.testing.assert_close(batch["observation.state"][0], torch.arange(7, dtype=torch.float32))
    torch.testing.assert_close(batch["observation.velocity"][0], torch.arange(7, dtype=torch.float32) + 10)
    torch.testing.assert_close(batch["observation.images.video_left"][0, :, 0, 0], torch.tensor([30, 20, 10]) / 255)


def test_pause_revokes_dispatch_and_drops_old_queue(session):
    current, policy = session
    current.resume()
    sent, held = [], []
    current.tick(observation(), send=sent.append, hold=lambda: held.append(True))
    wait_for(lambda: len(policy.calls) == 1)
    current.pause()
    policy.release.release()
    wait_for(lambda: current.engine._runtime.pending is None)
    assert current.tick(observation(), send=sent.append, hold=lambda: held.append(True)) is None
    assert not sent and held
    assert current.engine.action_queue.qsize() == 0


def test_worker_failure_surfaces_to_failure_exit(session):
    current, _ = session
    current.engine._runtime.fault("synthetic failure")
    with pytest.raises(RuntimeError, match="synthetic failure"):
        current.tick(observation(), send=lambda action: pytest.fail("must not send"), hold=lambda: None)


def test_source_timestamp_is_preserved(session):
    current, _ = session
    capture = observation()
    capture.camera_observation = {"cameras": {"video_left": {"capture_timestamp": capture.robot_timestamp - .1}}}
    current.bridge.observation(capture)
    assert current.bridge.observation_time == capture.robot_timestamp - .1


def test_arguments_use_lerobot_defaults_and_disable_our_scheduler(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"chunk_size": 50}))
    args = standard_rtc.parse_args([
        "--local-checkpoint", str(tmp_path), "--checkpoint-fps", "60", "--prompt", "pick",
    ])
    defaults = RTCInferenceConfig()
    assert args.rtc_engine_config == defaults
    assert args.query_frequency == args.first_chunk_size == 50
    assert not args.async_inference and args.async_prefetch_steps == 0
    assert args.blending_method == "none" and args.mixing_steps == 0
    assert not args.rtc and args.rtc_engine_config.rtc.enabled
    assert not args.pi_temporal_agg and not args.action_interp
    assert args.inference_timeout_ms is None


def test_dead_worker_required_before_reusing_policy(session, monkeypatch):
    current, _ = session
    current.engine.stop()
    with monkeypatch.context() as patch:
        patch.setattr(current.engine, "_rtc_thread", SimpleNamespace(is_alive=lambda: True))
        patch.setattr(current.engine, "stop", lambda: None)
        with pytest.raises(standard_rtc.RTCShutdownError, match="restart"):
            current.close()


@pytest.mark.parametrize("capture_failure", [False, True])
def test_live_loop_dispatch_and_failure_cleanup_use_existing_hardware_contract(monkeypatch, capture_failure):
    from config.task_config import select_task_config

    events = []

    class Hardware:
        interval_s = 1 / 60
        arms = {"left": SimpleNamespace(describe=lambda: SimpleNamespace(backend="piperx"))}

        def __init__(self, arms):
            pass

        def require_policy(self, metadata):
            events.append("validate")

        def capture(self, *args, **kwargs):
            if capture_failure:
                raise RuntimeError("synthetic camera failure")
            return observation()

        def live_arms(self):
            return self.arms

        def safe_stop(self, **kwargs):
            events.append("zero")

        def close(self):
            events.append("hardware close")

    class Arms:
        last_target = None

        def __init__(self, hardware):
            pass

        def connect_and_hold(self):
            events.append("connect")
            self.last_target = np.zeros(7)

        def submit(self, target):
            self.last_target = np.asarray(target)
            events.append("send")

        def holding(self):
            return nullcontext()

    class Session:
        def __init__(self, runtime):
            pass

        def start(self):
            events.append("start")

        def resume(self):
            events.append("resume")

        def pause(self):
            events.append("pause")

        def tick(self, observation, *, send, hold):
            target = torch.ones(7)
            send(target)
            return target

        def close(self):
            events.append("engine close")

    monkeypatch.setattr("hardware.runtime.HardwareRuntime", Hardware)
    monkeypatch.setattr("hardware.arm_factory.build_arms", lambda config: {})
    monkeypatch.setattr("inference.inference_direct.RuntimeArms", Arms)
    monkeypatch.setattr("inference.shared_hardware.validate_start_action", lambda *args: None)
    # Actual camera leases expose close(), not the context-manager protocol.
    monkeypatch.setattr("camera_utils.capture.acquire_camera_readers", lambda *args, **kwargs:
                        SimpleNamespace(close=lambda: events.append("cameras close")))
    monkeypatch.setattr(standard_rtc, "StandardRTCSession", Session)
    monkeypatch.setattr(standard_rtc.rollout, "wait_until_loop_deadline", lambda *args: None)
    runtime = SimpleNamespace(
        args=SimpleNamespace(_yaml_task=select_task_config("piperx_single"), max_timesteps=1),
        cameras=["video_overhead", "video_left"], hardware_metadata={},
    )
    inputs = Queue()
    inputs.put("c")
    if capture_failure:
        with pytest.raises(RuntimeError, match="camera failure"):
            standard_rtc.run_live(runtime, inputs)
        assert events.index("zero") < events.index("engine close")
    else:
        standard_rtc.run_live(runtime, inputs)
        assert "send" in events and "zero" not in events
    assert events.index("validate") < events.index("connect")
    assert events[-3:] == ["engine close", "cameras close", "hardware close"]
