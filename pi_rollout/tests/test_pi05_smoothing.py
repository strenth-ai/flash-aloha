"""Unit tests for pi_rollout Pi0.5 smoothing primitives and SmoothedPolicySession."""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest

from contracts.standard_image_processing import openpi_image_contract
from inference import inference_direct as direct
from inference.inference_remote import PolicyRuntime
from pi_rollout.pi05_rollout import SmoothedPolicySession, load_pi05_args
from pi_rollout.smoothing import (
    ActionGapInterpolator,
    TemporalAggregator,
    blend_actions,
    blend_rtc_boundary,
    bridge_from_command,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("method", ["linear", "exponential", "sigmoid"])
def test_blend_actions_matches_direct_inference(method):
    rng = np.random.default_rng(7)
    prev_chunk = rng.normal(size=(1, 50, 7)).astype(np.float32)
    new_chunk = rng.normal(size=(1, 50, 7)).astype(np.float32)

    expected = direct.blend_actions(
        prev_chunk, new_chunk, mixing_steps=6, query_frequency=20,
        prev_chunk_start_index=2, new_chunk_start_index=1, interp_type=method,
    )
    actual = blend_actions(
        prev_chunk, new_chunk, mixing_steps=6, query_frequency=20,
        prev_chunk_start_index=2, new_chunk_start_index=1, interp_type=method,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("method", ["linear", "exponential", "sigmoid"])
def test_blend_rtc_boundary_matches_direct_inference_and_preserves_prefix(method):
    rng = np.random.default_rng(11)
    prev_plan = rng.normal(size=(1, 50, 7)).astype(np.float32)
    new_chunk = rng.normal(size=(1, 50, 7)).astype(np.float32)
    boundary = 10

    expected = direct.blend_rtc_boundary(
        prev_plan, new_chunk, prev_next_index=15, boundary=boundary, steps=5, interp_type=method,
    )
    actual = blend_rtc_boundary(
        prev_plan, new_chunk, prev_next_index=15, boundary=boundary, steps=5, interp_type=method,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(actual[:, :boundary], new_chunk[:, :boundary])


def test_blend_rtc_boundary_rejects_short_previous_plan():
    prev_plan = np.zeros((1, 20, 7), dtype=np.float32)
    new_chunk = np.ones((1, 20, 7), dtype=np.float32)
    with pytest.raises(ValueError, match="previous plan has only"):
        blend_rtc_boundary(prev_plan, new_chunk, prev_next_index=10, boundary=8, steps=5)


@pytest.mark.parametrize("method", ["linear", "exponential", "sigmoid"])
def test_command_bridge_preserves_aligned_ramp_and_bounds_gripper(method):
    # A coherent trajectory needs no correction, including all seven outputs.
    incoming = np.broadcast_to(np.arange(10, 35)[None, :, None], (1, 25, 7)).astype(np.float32)
    actual = bridge_from_command(incoming, np.full(7, 9), np.full(7, 8), steps=5, interp_type=method)
    np.testing.assert_allclose(actual, incoming)

    # A fast prior closing velocity must not extrapolate through zero or away
    # from a new opening target. Conversely, opening must not overshoot closing.
    for last_width, previous_width, target_width in [(.001, .07, .04), (.06, 0, .01)]:
        target = np.full((1, 25, 7), target_width, dtype=np.float32)
        result = bridge_from_command(target, np.full(7, last_width), np.full(7, previous_width),
                                     steps=5, interp_type=method)
        np.testing.assert_allclose(result[0, 0], last_width)
        np.testing.assert_allclose(result[:, 4:], target[:, 4:])
        assert np.all(result >= min(last_width, target_width) - 1e-7)
        assert np.all(result <= max(last_width, target_width) + 1e-7)


def test_temporal_aggregator_exponential_weights_and_wraparound():
    agg = TemporalAggregator(num_queries=4, max_timesteps=10, action_dim=7, decay_k=0.005)
    c0 = np.ones((1, 4, 7), dtype=np.float32) * 1.0
    c1 = np.ones((1, 4, 7), dtype=np.float32) * 3.0
    agg.add_chunk(0, c0)
    agg.add_chunk(1, c1)

    selected = agg.select(1)
    assert selected is not None and selected.shape == (1, 7)
    w0 = np.exp(-0.005 * 1.0)
    w1 = np.exp(-0.005 * 0.0)
    expected = (w0 * 1.0 + w1 * 3.0) / (w0 + w1)
    np.testing.assert_allclose(selected, expected, rtol=1e-6, atol=1e-6)


def test_action_gap_interpolator_triggers_only_above_threshold():
    interp = ActionGapInterpolator(is_double_arm=False, threshold_rad=0.03, step_size_rad=0.05)
    qpos = np.zeros(7, dtype=np.float32)
    assert interp.build_steps(np.full(7, 0.005, dtype=np.float32), qpos, qpos, qpos) == []
    steps = interp.build_steps(np.full(7, 0.1, dtype=np.float32), qpos, qpos, qpos)
    assert len(steps) >= 2
    assert steps[0].shape == (1, 7)


class _FakeOpenPIClient:
    def __init__(self, chunk_fn):
        self._chunk_fn = chunk_fn
        self.calls = []
        self._ws = SimpleNamespace(close=lambda: None)
        self.server_metadata = {
            "model_family": "openpi",
            "request_schema": "openpi",
            "task_name": "piperx_single",
            "fps": 60.0,
            "action_dim": 7,
            "state_dim": 7,
            "action_horizon": 50,
            "action_command_style": "absolute",
            "camera_names": ["video_overhead", "video_left"],
            "robot_contract": {
                "robot_contract_version": 1,
                "arms": {"left": {"model": "PiperX"}},
            },
            "image_preprocessing": openpi_image_contract(
                {
                    "video_overhead": {"request_key": "video_overhead", "source_shape": [480, 640, 3]},
                    "video_left": {"request_key": "video_left", "source_shape": [480, 640, 3]},
                }
            ),
            "rtc_training_time": True,
            "rtc_max_prefix_steps": 20,
        }

    def infer(self, request):
        self.calls.append(request)
        actions = self._chunk_fn(len(self.calls) - 1, request)
        return {"actions": actions}

    def infer_with_timing(self, request):
        return self.infer(request), {"total_ms": 1.0, "encode_ms": 0.1, "network_ms": 0.9}


def _make_cli_args(**overrides):
    defaults = dict(
        remote_host=None, remote_port=None, api_key=None, prompt="pick cube",
        blending_method=None, mixing_steps=None, rtc=None, rtc_prefix_steps=None,
        temporal_agg=None, action_interp=None, masking_strategy=None, masking_config=None,
        num_rollouts=1, max_timesteps=200,
        warmup_steps=1, start_position_path="default", dry_run_episodes=1,
        dry_run_steps=50, dry_run_dataset_dir=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _fake_observe():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    return SimpleNamespace(
        qpos=np.zeros(7, dtype=np.float32),
        images={"video_overhead": img, "video_left": img},
    )


def test_smoothed_session_sync_and_rtc_blending():
    cfg_path = REPO_ROOT / "pi_rollout" / "configs" / "piperx_pi05_remote.yaml"
    args = load_pi05_args(cfg_path, _make_cli_args(blending_method="sigmoid", mixing_steps=4, rtc=True, rtc_prefix_steps=5))
    args.async_inference = False
    args.query_frequency = 10
    args.first_chunk_size = 10

    def chunk_fn(call_idx, _req):
        return np.full((50, 7), float(call_idx), dtype=np.float32)

    client = _FakeOpenPIClient(chunk_fn)
    runtime = PolicyRuntime(args, client)
    session = SmoothedPolicySession(
        runtime, blending_method="sigmoid", mixing_steps=4, temporal_agg=False
    )
    try:
        outputs = []
        for _ in range(18):
            act = session.tick(_fake_observe, "pick cube")
            assert act is not None
            outputs.append(act[0, 0])
            session.committed(act[0])
        # First 10 steps from chunk 0 (0.0); steps 10..14 pinned prefix from chunk 1 (1.0);
        # steps 15..17 crossfaded between chunk 0 (0.0) and chunk 1 (1.0) -> strictly in (0, 1).
        assert all(abs(v - 0.0) < 1e-6 for v in outputs[:10])
        assert all(0.0 < v < 1.0 for v in outputs[15:18])
    finally:
        session.close()


def test_smoothed_session_async_blending_and_temporal_agg():
    cfg_path = REPO_ROOT / "pi_rollout" / "configs" / "piperx_pi05_remote.yaml"
    args = load_pi05_args(cfg_path, _make_cli_args(temporal_agg=True, rtc=False))
    assert args.async_inference is False

    client = _FakeOpenPIClient(lambda idx, _req: np.full((50, 7), float(idx + 1), dtype=np.float32))
    runtime = PolicyRuntime(args, client)
    session = SmoothedPolicySession(runtime, blending_method="none", temporal_agg=True)
    try:
        for _ in range(5):
            act = session.tick(_fake_observe, "pick cube")
            assert act is not None and np.isfinite(act).all()
            session.committed(act[0])
        assert session.queries == 5
    finally:
        session.close()


def test_smoothed_session_async_worker_blends_on_handoff():
    cfg_path = REPO_ROOT / "pi_rollout" / "configs" / "piperx_pi05_remote.yaml"
    args = load_pi05_args(cfg_path, _make_cli_args(blending_method="linear", mixing_steps=4, rtc=False))
    args.async_inference = True  # Exercise the worker independently of the operator's YAML setting.
    args.query_frequency = 10
    args.first_chunk_size = 10
    args.async_prefetch_steps = 5

    client = _FakeOpenPIClient(lambda idx, _req: np.full((50, 7), float(idx), dtype=np.float32))
    runtime = PolicyRuntime(args, client)
    session = SmoothedPolicySession(runtime, blending_method="linear", mixing_steps=4)
    try:
        # Step 0 submits async query 0; wait briefly for worker thread to return chunk 0.
        assert session.tick(_fake_observe, "pick cube") is None
        deadline = time.monotonic() + 2.0
        act = None
        while time.monotonic() < deadline and act is None:
            act = session.tick(_fake_observe, "pick cube")
            if act is None:
                time.sleep(0.005)
        assert act is not None
        session.committed(act[0])
        for _ in range(25):
            act = session.tick(_fake_observe, "pick cube")
            assert act is not None and np.isfinite(act).all()
            session.committed(act[0])
            time.sleep(0.002)
        assert session.queries >= 2
    finally:
        session.close()


@pytest.mark.parametrize("execution,overlap", [(25, 25), (25, 20), (30, 20)])
@pytest.mark.parametrize("blending", ["none", "sigmoid"])
@pytest.mark.parametrize("slow_response", [False, True])
def test_async_ramp_alignment_across_handoffs_and_holds(
    monkeypatch, execution, overlap, blending, slow_response,
):
    from inference import policy_chunks
    from inference.policy_transport import TimingStats
    ticks, deadlines = [0], []
    response_steps = 30 if slow_response else overlap - 1

    class Worker:
        def __init__(self, **kwargs):
            self.request = None
            deadlines.append(kwargs['max_delay_s'])

        def start(self):
            pass

        def stop(self, **kwargs):
            pass

        def reset(self):
            self.request = None

        def has_work_pending(self):
            return self.request is not None

        def raise_if_failed(self):
            pass

        def submit(self, **request):
            request['sent_tick'] = ticks[0]
            self.request = request
            return True

        def poll_result(self):
            request = self.request
            if request is None:
                return None
            if request['query_index'] and ticks[0] - request['sent_tick'] < response_steps:
                return None
            self.request = None
            # Each prediction describes the next 50 time-aligned joint/gripper targets.
            ramp = request['qpos'][0] + np.arange(50, dtype=np.float32)
            actions = np.broadcast_to(ramp[None, :, None], (1, 50, 7)).copy()
            return dict(request, action_chunk=actions, query_timing={}, latency_s=response_steps / 60)

    monkeypatch.setattr(policy_chunks, 'AsyncOpenPIQueryWorker', Worker)
    args = SimpleNamespace(async_inference=True, fps=60, query_frequency=execution,
                           async_prefetch_steps=overlap, rtc=False,
                           inference_timeout_ms=667 if slow_response else None)
    runtime = SimpleNamespace(args=args, client=None, query=lambda: None, horizon=50,
                              timing=TimingStats(enabled=False, interval=1), rtc_metadata=lambda prefix: {})
    session = SmoothedPolicySession(runtime, blending_method=blending)
    outputs, holds = [], 0
    try:
        for tick in range(500):
            ticks[0] = tick
            action = session.tick(lambda: SimpleNamespace(images={}, qpos=np.full(7, session.step)), '')
            if action is not None:
                outputs.append(action[0])
                session.committed(action[0])
            elif outputs:
                holds += 1
            if len(outputs) == 200:
                break
    finally:
        session.close()
    expected = np.broadcast_to(np.arange(200)[:, None], (200, 7))
    if slow_response and blending != 'none' and execution + overlap == 50:
        # A timed hold means resuming from rest, rather than extrapolating the
        # pre-hold velocity. Only the five-action bridge differs from the ramp;
        # its indices still catch up without moving backward or skipping ahead.
        untouched = np.ones(200, dtype=bool)
        for boundary in range(2 * execution, 200 - 4, execution):
            untouched[boundary:boundary + 5] = False
            np.testing.assert_allclose(outputs[boundary], boundary - 1, atol=1e-5)
            np.testing.assert_allclose(outputs[boundary + 4], boundary + 4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(outputs)[untouched], expected[untouched], atol=1e-5)
        assert np.all(np.diff(outputs, axis=0) >= -1e-5)
    else:
        np.testing.assert_allclose(outputs, expected, atol=1e-5)
    assert deadlines == [0.667 if slow_response else overlap / 60]
    assert bool(holds) is slow_response


@pytest.mark.parametrize("slow_response", [False, True])
def test_async_bridges_three_later_disagreeing_handoffs(monkeypatch, slow_response):
    from inference import policy_chunks
    from inference.policy_transport import TimingStats

    ticks = [0]
    response_steps = 30 if slow_response else 24
    levels = [.01, .05, .02, .06, .03, .04]

    class Worker:
        def __init__(self, **kwargs):
            self.request = None

        def start(self):
            pass

        def stop(self, **kwargs):
            pass

        def reset(self):
            self.request = None

        def has_work_pending(self):
            return self.request is not None

        def raise_if_failed(self):
            pass

        def submit(self, **request):
            self.request = dict(request, sent_tick=ticks[0])

        def poll_result(self):
            request = self.request
            if request is None or ticks[0] - request['sent_tick'] < response_steps:
                return None
            self.request = None
            target = np.full((1, 50, 7), levels[request['query_index']], dtype=np.float32)
            return dict(request, action_chunk=target, query_timing={}, latency_s=response_steps / 60)

    monkeypatch.setattr(policy_chunks, 'AsyncOpenPIQueryWorker', Worker)
    args = SimpleNamespace(async_inference=True, fps=60, query_frequency=25,
                           async_prefetch_steps=25, rtc=False, inference_timeout_ms=667)
    runtime = SimpleNamespace(args=args, client=None, query=lambda: None, horizon=50,
                              timing=TimingStats(enabled=False, interval=1), rtc_metadata=lambda prefix: {})
    session = SmoothedPolicySession(runtime, blending_method='sigmoid', mixing_steps=5)
    outputs = []
    holds = 0
    try:
        for tick in range(400):
            ticks[0] = tick
            action = session.tick(lambda: SimpleNamespace(images={}, qpos=np.zeros(7)), '')
            if action is not None:
                outputs.append(action[0].copy())
                session.committed(action[0])
            elif outputs:
                holds += 1
            if len(outputs) == 125:
                break
        assert len(outputs) == 125
        outputs = np.asarray(outputs)
        # The first handoff has a genuine old future crossfade. Each of the
        # next THREE handoffs has no future reserve and needs a command bridge.
        for boundary, old, new in [(50, .05, .02), (75, .02, .06), (100, .06, .03)]:
            window = outputs[boundary:boundary + 5]
            np.testing.assert_allclose(window[0], old)
            np.testing.assert_allclose(window[-1], new)
            assert np.all((window[1:-1] > min(old, new)) & (window[1:-1] < max(old, new)))
            assert np.all(np.diff(window, axis=0) * np.sign(new - old) >= -1e-7)
        assert bool(holds) is slow_response
        session.reset()
        assert session.prev_action is None and session.prev_prev_action is None
    finally:
        session.close()


def test_inference_hold_discards_command_velocity(monkeypatch):
    from inference import policy_chunks
    from inference.policy_transport import TimingStats

    class Worker:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def stop(self, **kwargs):
            pass

        def reset(self):
            pass

        def has_work_pending(self):
            return True

        def raise_if_failed(self):
            pass

        def poll_result(self):
            return None

    monkeypatch.setattr(policy_chunks, 'AsyncOpenPIQueryWorker', Worker)
    args = SimpleNamespace(async_inference=True, fps=60, query_frequency=25,
                           async_prefetch_steps=25, rtc=False, inference_timeout_ms=667)
    runtime = SimpleNamespace(args=args, client=None, query=lambda: None, horizon=50,
                              timing=TimingStats(enabled=False, interval=1))
    session = SmoothedPolicySession(runtime, mixing_steps=5)
    try:
        session.actions = session.full_actions = np.full((1, 25, 7), .03, dtype=np.float32)
        session.step = session.chunk_step = 25
        session.prev_action = np.full(7, .03, dtype=np.float32)
        session.prev_prev_action = np.full(7, .02, dtype=np.float32)
        assert session.tick(lambda: pytest.fail('Unexpected observation during hold'), '') is None
        assert session.prev_prev_action is None
        target = np.full((1, 25, 7), .06, dtype=np.float32)
        bridged = session._merge_with_blending(target, 0, 25)
        np.testing.assert_allclose(bridged[0, 0], .03)
        np.testing.assert_allclose(bridged[0, 4], .06)
    finally:
        session.close()


def test_async_rejects_execution_window_shorter_than_overlap():
    from inference.policy_transport import TimingStats

    args = SimpleNamespace(async_inference=True, fps=60, query_frequency=10,
                           async_prefetch_steps=40, rtc=False)
    runtime = SimpleNamespace(args=args, horizon=50, client=None, query=lambda: None,
                              timing=TimingStats(enabled=False, interval=1))
    with pytest.raises(ValueError, match="execution window.*overlap"):
        SmoothedPolicySession(runtime)


def test_exhausted_chunk_raises_instead_of_repeating_last_target():
    from inference.policy_chunks import InferenceDelayExceeded, select_action_from_openpi_chunk

    actions = np.broadcast_to(np.arange(10)[None, :, None], (1, 10, 7)).copy()
    np.testing.assert_array_equal(select_action_from_openpi_chunk(
        all_actions=actions, elapsed_from_chunk_update=9, chunk_start_index=0), np.full((1, 7), 9))
    with pytest.raises(InferenceDelayExceeded, match="exhausted"):
        select_action_from_openpi_chunk(all_actions=actions, elapsed_from_chunk_update=10, chunk_start_index=0)


def test_smoothed_session_applies_masker_without_mutating_observation():
    cfg_path = REPO_ROOT / "pi_rollout" / "configs" / "piperx_pi05_remote.yaml"
    args = load_pi05_args(
        cfg_path,
        _make_cli_args(
            blending_method="none",
            rtc=False,
            masking_strategy="arm_cameras",
            masking_config=str(REPO_ROOT / "calibration" / "masking" / "masking.yaml"),
        ),
    )
    args.async_inference = False
    args.query_frequency = 10
    args.first_chunk_size = 10

    client = _FakeOpenPIClient(lambda idx, _req: np.ones((50, 7), dtype=np.float32))
    runtime = PolicyRuntime(args, client)
    session = SmoothedPolicySession(
        runtime,
        blending_method="none",
        masking_strategy=args.masking_strategy,
        masking_config=args.masking_config,
    )
    try:
        overhead = np.full((480, 640, 3), 200, dtype=np.uint8)
        wrist = np.full((480, 640, 3), 150, dtype=np.uint8)
        obs = SimpleNamespace(
            qpos=np.zeros(7, dtype=np.float32),
            images={"video_overhead": overhead, "video_left": wrist},
        )
        act = session.tick(lambda: obs, "pick cube")
        assert act is not None
        # arm_cameras blanks video_left in the request sent to OpenPI, while leaving obs untouched.
        req = client.calls[0]
        assert np.all(req["video_left"] == 0)
        assert np.any(req["video_overhead"] > 0)
        assert np.all(obs.images["video_left"] == 150)
    finally:
        session.close()
