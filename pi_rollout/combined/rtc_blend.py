"""Guided RTC plus sigmoid blending using the shared policy."""
from copy import copy

import yaml

from pi_rollout import pi05_rollout as core
from pi_rollout.combined.shared_policy import SharedPolicy
from pi_rollout.pi05_rollout_rtc import GuidedRTCPi05Runtime, validate_rtc_args


class RTCBlendRollout:
    name = "rtc_blend"
    label = "rtc with blend"

    def _run(self, shared: SharedPolicy, cli, inputs):
        config_path = core.REPO_ROOT / "pi_rollout/configs/piperx_pi05_rtc.yaml"
        selected = copy(cli)
        selected.rtc = True
        selected.blending_method = None
        selected.mixing_steps = None
        selected.temporal_agg = False
        selected.action_interp = False
        args = core.load_pi05_args(config_path, selected)
        rtc = (yaml.safe_load(config_path.read_text()) or {}).get("rtc", {})
        args.rtc_guidance_weight = float(rtc.get("guidance_weight", 10.0))
        args.rtc_soft_steps = int(rtc.get("soft_steps", 5))
        validate_rtc_args(args)
        runtime = shared.runtime(args, runtime_cls=GuidedRTCPi05Runtime)
        return core.run_live(args, policy=runtime, inputs=inputs)

