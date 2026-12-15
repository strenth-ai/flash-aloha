"""Load one local Pi0.5 policy and lend it to sequential rollout runtimes."""
from __future__ import annotations

from pi_rollout.local_pi05 import LocalPi05Runtime


class SharedPolicy:
    def __init__(self, args):
        loaded = LocalPi05Runtime(args)
        self.policy = loaded.policy
        self.preprocessor = loaded.preprocessor
        self.postprocessor = loaded.postprocessor
        self.horizon = loaded.horizon

    def runtime(self, args, *, runtime_cls=None, rtc_config=None):
        runtime_cls = runtime_cls or LocalPi05Runtime
        self.policy.config.rtc_config = rtc_config
        self.policy.init_rtc_processor()
        return runtime_cls(
            args,
            policy=self.policy,
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
        )

