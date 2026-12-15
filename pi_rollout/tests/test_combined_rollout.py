"""Shared combined-launcher checks; no model weights, cameras, or robot access."""
from queue import Queue
from types import SimpleNamespace

from pi_rollout import pi05_rollout as core
from pi_rollout import standard_rtc as native_rtc
from pi_rollout.combined.blend import BlendRollout
from pi_rollout.combined.rtc_blend import RTCBlendRollout
from pi_rollout.combined import shared_policy
from pi_rollout.combined import rollout as combined_rollout
from pi_rollout.combined.standard import StandardRollout
from pi_rollout.combined.standard_rtc import StandardRTCRollout
from pi_rollout.pi05_rollout_rtc import GuidedRTCPi05Runtime


def test_shared_policy_reuses_one_loaded_policy_and_switches_rtc(monkeypatch):
    class Policy:
        def __init__(self):
            self.config = SimpleNamespace(rtc_config="initial")
            self.rtc_configs = []

        def init_rtc_processor(self):
            self.rtc_configs.append(self.config.rtc_config)

    policy = Policy()
    preprocessor = object()
    postprocessor = object()
    loaded = SimpleNamespace(
        policy=policy, preprocessor=preprocessor, postprocessor=postprocessor, horizon=50
    )
    monkeypatch.setattr(shared_policy, "LocalPi05Runtime", lambda _args: loaded)
    shared = shared_policy.SharedPolicy(SimpleNamespace())
    created = []

    class Runtime:
        def __init__(self, args, **parts):
            created.append((args, parts))

    plain_args, rtc_args = object(), object()
    shared.runtime(plain_args, runtime_cls=Runtime)
    rtc_config = object()
    shared.runtime(rtc_args, runtime_cls=Runtime, rtc_config=rtc_config)

    assert shared.policy is policy
    assert policy.rtc_configs == [None, rtc_config]
    assert [item[0] for item in created] == [plain_args, rtc_args]
    assert all(item[1] == {
        "policy": policy,
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
    } for item in created)


def test_four_strategies_reuse_shared_policy_with_expected_schedules(monkeypatch):
    cli = core.build_parser().parse_args([
        "--local-checkpoint", "/unused", "--checkpoint-fps", "60",
        "--prompt", "pick up the blue box",
    ])
    cli.persistent = True
    shared_calls = []

    class Shared:
        horizon = 50

        def runtime(self, args, **options):
            runtime = SimpleNamespace(args=args)
            shared_calls.append((runtime, options))
            return runtime

    core_runs, native_runs = [], []
    monkeypatch.setattr(core, "run_live", lambda args, *, policy, inputs: core_runs.append((args, policy)))
    monkeypatch.setattr(native_rtc, "run_live", lambda runtime, inputs: native_runs.append(runtime))
    shared = Shared()

    StandardRollout()._run(shared, cli, object())
    StandardRTCRollout()._run(shared, cli, object())
    BlendRollout()._run(shared, cli, object())
    RTCBlendRollout()._run(shared, cli, object())

    standard, standard_rtc, blend, rtc_blend = [call[0].args for call in shared_calls]
    assert (standard.query_frequency, standard.async_inference, standard.blending_method, standard.rtc) == (
        50, False, "none", False,
    )
    assert shared_calls[1][1]["runtime_cls"] is native_rtc.StandardRTCRuntime
    assert shared_calls[1][1]["rtc_config"].enabled
    assert not standard_rtc.async_inference
    assert standard_rtc.max_timesteps == 1800
    assert (blend.query_frequency, blend.async_prefetch_steps, blend.blending_method, blend.mixing_steps) == (
        25, 25, "sigmoid", 10,
    )
    assert shared_calls[3][1]["runtime_cls"] is GuidedRTCPi05Runtime
    assert (rtc_blend.query_frequency, rtc_blend.async_prefetch_steps, rtc_blend.mixing_steps, rtc_blend.rtc) == (
        25, 20, 5, True,
    )
    assert len(core_runs) == 3
    assert native_runs == [shared_calls[1][0]]


def test_recordings_are_numbered_per_strategy(monkeypatch, tmp_path):
    monkeypatch.setattr(combined_rollout, "REPO_ROOT", tmp_path)
    first = combined_rollout.next_recording_path("standard_rtc")
    assert first == tmp_path / "eval/standard_rtc/recording_1.mp4"
    first.write_bytes(b"existing")
    assert combined_rollout.next_recording_path("standard_rtc").name == "recording_2.mp4"
    assert combined_rollout.next_recording_path("blend").name == "recording_1.mp4"


def test_outcome_is_requested_and_saved_beside_video(tmp_path):
    inputs = Queue()
    inputs.put("ignored")
    inputs.put("s")
    assert combined_rollout.ask_outcome(inputs) == "success"

    video = tmp_path / "recording_3.mp4"
    label = combined_rollout.save_outcome(video, "success")
    assert label == tmp_path / "recording_3.txt"
    assert label.read_text() == "success\n"


def test_failed_rollout_recording_is_discarded(tmp_path):
    video = tmp_path / "recording_4.mp4"
    label = tmp_path / "recording_4.txt"
    video.write_bytes(b"partial")
    label.write_text("success\n")
    combined_rollout.discard_recording(video)
    assert not video.exists()
    assert not label.exists()
