"""Guided RTC checks using real guidance math and synthetic trajectories; no hardware."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from inference import policy_chunks
from pi_rollout import pi05_rollout, pi05_rollout_rtc
from pi_rollout.pi05_rollout_rtc import GuidedRTCPi05Runtime
from pi_rollout.tests.test_local_pi05 import _args


def rtc_args(tmp_path):
    args = _args(tmp_path)
    args.rtc = True
    args.async_prefetch_steps = 20
    args.inference_timeout_ms = 667
    args.rtc_soft_steps = 5
    args.rtc_guidance_weight = 10.0
    args.blending_method = "sigmoid"
    args.mixing_steps = 5
    args.pi_temporal_agg = False
    args.action_interp = False
    args.live_startup_warmup_steps = 2
    return args


class GuidedPolicy:
    """Exercise LeRobot's actual gradient-based RTC without loading model weights."""

    def __init__(self):
        self.config = SimpleNamespace()
        self.calls = []

    def eval(self):
        return self

    def init_rtc_processor(self):
        from lerobot.policies.rtc.modeling_rtc import RTCProcessor

        self.rtc = RTCProcessor(self.config.rtc_config)

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        assert not torch.is_inference_mode_enabled()
        assert batch.get("action") is None
        self.calls.append(kwargs)
        noise = torch.zeros(1, 50, 7)
        velocity = self.rtc.denoise_step(
            noise, kwargs.get("prev_chunk_left_over"), kwargs.get("inference_delay"),
            0.5, lambda x: torch.zeros_like(x),
            execution_horizon=kwargs.get("execution_horizon"),
        )
        return noise - 0.1 * velocity


def runtime_and_inputs(tmp_path):
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import NormalizerProcessorStep, PolicyProcessorPipeline

    # Use LeRobot's real action normalization, including different joint/gripper
    # scales, to catch accidentally feeding physical units into guided denoising.
    mean = torch.arange(7, dtype=torch.float32)
    scale = torch.arange(1, 8, dtype=torch.float32)
    preprocessor = PolicyProcessorPipeline(steps=[NormalizerProcessorStep(
        features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        norm_map={FeatureType.ACTION: NormalizationMode.MEAN_STD},
        stats={"action": {"mean": mean, "std": scale}},
    )])
    policy = GuidedPolicy()
    runtime = GuidedRTCPi05Runtime(
        rtc_args(tmp_path), policy=policy, preprocessor=preprocessor,
        postprocessor=lambda x: x * scale + mean,
    )
    images = {name: np.zeros((480, 640, 3), dtype=np.uint8) for name in runtime.cameras}
    images["observation.velocity"] = np.zeros(7, dtype=np.float32)
    return runtime, policy, images, mean, scale


def test_guided_rtc_normalizes_prefix_and_runs_real_autograd(tmp_path):
    runtime, policy, images, mean, scale = runtime_and_inputs(tmp_path)
    prefix = np.broadcast_to((mean + scale).numpy(), (25, 7)).copy()
    metadata = runtime.rtc_metadata(prefix)
    prefix[:] = -100  # The queued prefix owns its data independently.
    # Also prove that an outer inference context cannot disable RTC's autograd.
    with torch.inference_mode():
        actions, _, shape = runtime.query(
            runtime.client, images, np.zeros(7), "pick cube", query_index=0,
            rtc_metadata=metadata,
        )
    call, = policy.calls
    assert call["inference_delay"] == 20
    assert call["execution_horizon"] == 25
    torch.testing.assert_close(call["prev_chunk_left_over"], torch.ones(1, 25, 7))
    assert shape == (1, 50, 7)
    np.testing.assert_allclose(actions[0, 0], (mean + .2 * scale).numpy(), atol=1e-6)
    np.testing.assert_allclose(actions[0, 30], mean.numpy(), atol=1e-6)
    assert policy.config.rtc_config.mode == "guided"
    assert runtime.args.rtc  # The base validation copy must not disable RTC.


def test_second_warmup_is_guided_and_reset_discards_its_prefix(tmp_path):
    runtime, policy, images, _, _ = runtime_and_inputs(tmp_path)
    kwargs = dict(query_index=0, rtc_metadata={})
    for _ in range(2):
        runtime.warmup_query(runtime.client, images, np.zeros(7), "pick cube", **kwargs)
    assert policy.calls[0] == {}
    assert policy.calls[1]["inference_delay"] == 20
    runtime.reset()
    runtime.warmup_query(runtime.client, images, np.zeros(7), "pick cube", **kwargs)
    assert policy.calls[2] == {}
    # Initial production inference also starts fresh, not from warm-up actions.
    runtime.query(runtime.client, images, np.zeros(7), "pick cube", **kwargs)
    assert policy.calls[3] == {}


@pytest.mark.parametrize("field,value,message", [
    ("rtc", False, "requires RTC"),
    ("async_inference", False, "asynchronous"),
    ("action_interp", True, "interpolation disabled"),
    ("pi_temporal_agg", True, "aggregation"),
    ("rtc_soft_steps", 0, "soft_steps"),
    ("rtc_guidance_weight", float("nan"), "finite"),
    ("rtc_guidance_weight", 0, "positive"),
    ("live_startup_warmup_steps", 1, "warm-up"),
    ("async_prefetch_steps", 25, "checkpoint horizon"),
    ("mixing_steps", 10, "checkpoint horizon"),
])
def test_invalid_rtc_settings_fail_before_model_or_hardware(tmp_path, field, value, message):
    args = rtc_args(tmp_path)
    setattr(args, field, value)
    with pytest.raises(ValueError, match=message):
        GuidedRTCPi05Runtime(args, policy=object())


@pytest.mark.parametrize("prefix", [np.zeros((24, 7)), np.zeros((25, 6)), np.full((25, 7), np.nan)])
def test_invalid_previous_trajectory_is_rejected(tmp_path, prefix):
    runtime, *_ = runtime_and_inputs(tmp_path)
    with pytest.raises(ValueError, match="trajectory"):
        runtime.rtc_metadata(prefix)


@pytest.mark.parametrize("slow_response", [False, True])
def test_rtc_prefixes_and_blending_remain_aligned_across_holds_and_handoffs(
    monkeypatch, tmp_path, slow_response,
):
    runtime, *_ = runtime_and_inputs(tmp_path)
    ticks, requests = [0], []

    class Worker:
        def __init__(self, **kwargs):
            self.request = None

        def start(self):
            pass

        def stop(self, **kwargs):
            pass

        def reset(self):
            self.request = None

        def raise_if_failed(self):
            pass

        def has_work_pending(self):
            return self.request is not None

        def submit(self, **request):
            self.request = dict(request, tick=ticks[0])
            requests.append(request)
            return True

        def poll_result(self):
            request = self.request
            response_steps = 30 if slow_response and request and request["query_index"] else 1
            if request is None or ticks[0] - request["tick"] < response_steps:
                return None
            self.request = None
            ramp = request["qpos"][0] + np.arange(50, dtype=np.float32)
            return dict(request, action_chunk=np.broadcast_to(ramp[None, :, None], (1, 50, 7)).copy(),
                        latency_s=response_steps / 60)

    monkeypatch.setattr(policy_chunks, "AsyncOpenPIQueryWorker", Worker)
    session = pi05_rollout.SmoothedPolicySession(runtime, blending_method="sigmoid", mixing_steps=5)
    outputs, holds = [], 0
    try:
        for tick in range(400):
            ticks[0] = tick
            observe = lambda: SimpleNamespace(
                qpos=np.full(7, session.step, dtype=np.float32), qvel=np.zeros(7), images={})
            action = session.tick(observe, "pick cube")
            if action is not None:
                outputs.append(action[0])
                session.committed(action[0])
            elif outputs:
                holds += 1
            if len(outputs) == 150:
                break
    finally:
        session.close()
    np.testing.assert_allclose(outputs, np.broadcast_to(np.arange(150)[:, None], (150, 7)), atol=1e-5)
    assert requests[0]["rtc_metadata"] == {}
    for request in requests[1:]:
        expected = request["qpos"][0] + np.arange(25)
        np.testing.assert_allclose(request["rtc_metadata"]["guided_prefix"],
                                   np.broadcast_to(expected[:, None], (25, 7)))
    assert bool(holds) is slow_response
    session.reset()
    session.tick(observe, "pick cube")
    assert requests[-1]["rtc_metadata"] == {}


def test_next_rtc_prefix_includes_blended_commands(monkeypatch, tmp_path):
    runtime, *_ = runtime_and_inputs(tmp_path)
    runtime.args.query_frequency = runtime.args.first_chunk_size = 20
    requests = []

    class Worker:
        def __init__(self, **kwargs):
            self.request = None

        def start(self):
            pass

        def stop(self, **kwargs):
            pass

        def reset(self):
            self.request = None

        def raise_if_failed(self):
            pass

        def has_work_pending(self):
            return self.request is not None

        def submit(self, **request):
            requests.append(request)
            self.request = request
            return True

        def poll_result(self):
            request = self.request
            if request is None:
                return None
            self.request = None
            return dict(request, action_chunk=np.full((1, 50, 7), request["query_index"], dtype=np.float32),
                        latency_s=.01)

    monkeypatch.setattr(policy_chunks, "AsyncOpenPIQueryWorker", Worker)
    session = pi05_rollout.SmoothedPolicySession(runtime, blending_method="sigmoid", mixing_steps=5)
    try:
        for _ in range(30):
            action = session.tick(lambda: SimpleNamespace(qpos=np.zeros(7), qvel=np.zeros(7), images={}), "")
            if len(requests) >= 3:
                break
            if action is not None:
                session.committed(action[0])
        assert len(requests) == 3
        assert 0 < session.actions[0, 0, 0] < 1
        np.testing.assert_allclose(requests[-1]["rtc_metadata"]["guided_prefix"][:5], session.actions[0, :5])
    finally:
        session.close()


def test_rtc_cli_selects_separate_backend_and_profile(monkeypatch):
    captured = []
    monkeypatch.setattr(sys, "argv", ["pi05_rollout_rtc.py", "--local-checkpoint", "/unused",
                                     "--checkpoint-fps", "60", "--dry-run"])
    monkeypatch.setattr(pi05_rollout, "execute_rollout", lambda args, **kw: captured.append((args, kw)) or 0)
    assert pi05_rollout_rtc.main() == 0
    (args, kwargs), = captured
    assert kwargs == {"dry_run": True}
    assert args.rtc and args._local_runtime_factory is GuidedRTCPi05Runtime
    assert (args.query_frequency, args.async_prefetch_steps, args.rtc_soft_steps) == (25, 20, 5)
    assert args.inference_timeout_ms == 667
