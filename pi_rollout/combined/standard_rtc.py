"""LeRobot native RTC rollout using the shared policy."""
from copy import copy

from lerobot.inference import RTCInferenceConfig

from pi_rollout import pi05_rollout as core
from pi_rollout import standard_rtc as native_rtc
from pi_rollout.combined.shared_policy import SharedPolicy


class StandardRTCRollout:
    name = "standard_rtc"
    label = "standard RTC"
    max_timesteps = 1800

    def _run(self, shared: SharedPolicy, cli, inputs):
        selected = copy(cli)
        selected.rtc = False
        selected.blending_method = "none"
        selected.mixing_steps = 0
        selected.temporal_agg = False
        selected.action_interp = False
        args = core.load_pi05_args(core.REPO_ROOT / "pi_rollout/configs/piperx_pi05_local.yaml", selected)
        args.max_timesteps = self.max_timesteps
        args.query_frequency = args.first_chunk_size = shared.horizon
        args.async_inference = False
        args.async_prefetch_steps = 0
        args.inference_timeout_ms = None
        args.rtc_engine_config = RTCInferenceConfig()
        runtime = shared.runtime(
            args,
            runtime_cls=native_rtc.StandardRTCRuntime,
            rtc_config=args.rtc_engine_config.rtc,
        )
        return native_rtc.run_live(runtime, inputs)

