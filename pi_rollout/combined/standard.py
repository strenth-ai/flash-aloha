"""Standard synchronous rollout using the shared policy."""
from copy import copy

from pi_rollout import pi05_rollout as core
from pi_rollout.combined.shared_policy import SharedPolicy


class StandardRollout:
    name = "standard"
    label = "standard"

    def _run(self, shared: SharedPolicy, cli, inputs):
        selected = copy(cli)
        selected.rtc = False
        selected.blending_method = "none"
        selected.mixing_steps = 0
        selected.temporal_agg = False
        selected.action_interp = False
        args = core.load_pi05_args(core.REPO_ROOT / "pi_rollout/configs/piperx_pi05_local.yaml", selected)
        args.query_frequency = args.first_chunk_size = shared.horizon
        args.async_inference = False
        args.async_prefetch_steps = 0
        args.inference_timeout_ms = None
        runtime = shared.runtime(args)
        return core.run_live(args, policy=runtime, inputs=inputs)

