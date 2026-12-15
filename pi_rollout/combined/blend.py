"""Fixed-overlap sigmoid-blended rollout using the shared policy."""
from copy import copy

from pi_rollout import pi05_rollout as core
from pi_rollout.combined.shared_policy import SharedPolicy


class BlendRollout:
    name = "blend"
    label = "blend"

    def _run(self, shared: SharedPolicy, cli, inputs):
        selected = copy(cli)
        selected.rtc = False
        selected.blending_method = None
        selected.mixing_steps = None
        selected.temporal_agg = False
        selected.action_interp = False
        args = core.load_pi05_args(core.REPO_ROOT / "pi_rollout/configs/piperx_pi05_local.yaml", selected)
        runtime = shared.runtime(args)
        return core.run_live(args, policy=runtime, inputs=inputs)

