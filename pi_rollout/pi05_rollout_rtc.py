#!/usr/bin/env python3
"""Local PiperX Pi0.5 rollout with inference-time guided RTC and optional blending.

Uses ordinary Pi0.5 weights; training-time RTC is not required. The shared
runner owns masking, asynchronous scheduling, controls, recording, and safe exit.
"""
from __future__ import annotations

from copy import copy
import json
from pathlib import Path
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_rollout import pi05_rollout as rollout
from pi_rollout.local_pi05 import LocalPi05Runtime


class GuidedRTCPi05Runtime(LocalPi05Runtime):
    """Guide denoising with the time-aligned, normalized previous trajectory."""

    def __init__(self, args, *, policy=None, preprocessor=None, postprocessor=None):
        validate_rtc_args(args)
        saved = json.loads((Path(args.local_checkpoint).expanduser() / "config.json").read_text())
        blend_steps = args.mixing_steps if args.blending_method != "none" else 0
        reserved = max(args.rtc_soft_steps, blend_steps)
        if args.query_frequency + args.async_prefetch_steps + reserved > saved["chunk_size"]:
            raise ValueError(
                "Guided RTC needs execution + overlap + max(soft steps, blending steps) "
                "to fit the checkpoint horizon; 25 + 20 + 5 fits 50 actions"
            )
        # Reuse the plain runtime's checkpoint, rate, mask, and robot checks.
        # Only this subclass implements guided inference; the plain entry point
        # continues rejecting RTC rather than silently ignoring it.
        plain_args = copy(args)
        plain_args.rtc = False
        super().__init__(plain_args, policy=policy, preprocessor=preprocessor, postprocessor=postprocessor)
        self.args = args
        self._warmup_chunk = None
        if policy is not None:
            self.configure_policy(self.policy.config)
            self.policy.init_rtc_processor()

    def configure_policy(self, config):
        from lerobot.configs import RTCAttentionSchedule
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        config.rtc_config = RTCConfig(
            enabled=True,
            mode="guided",
            execution_horizon=self.args.async_prefetch_steps + self.args.rtc_soft_steps,
            max_guidance_weight=self.args.rtc_guidance_weight,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
        )

    def reset(self):
        super().reset()
        self._warmup_chunk = None

    def rtc_metadata(self, prefix=None):
        if prefix is None:
            return {}
        prefix = np.asarray(prefix, dtype=np.float32)
        delay = self.args.async_prefetch_steps
        horizon = delay + self.args.rtc_soft_steps
        if prefix.ndim != 2 or prefix.shape[1] != self.action_dim or not np.isfinite(prefix).all():
            raise ValueError("Guided RTC requires a finite (steps, 7) previous trajectory")
        if len(prefix) < horizon:
            raise ValueError("Previous trajectory does not cover the committed prefix and RTC soft steps")
        # This scheduler deliberately hands off after exactly `delay` executed
        # actions, even if inference finishes early. A bounded hold does not
        # advance that clock. Use this scheduled delay, not wall-clock latency.
        return {
            "guided_prefix": prefix[:horizon].copy(),
            "inference_delay": delay,
            "execution_horizon": horizon,
        }

    def predict_batch(self, batch, rtc_metadata):
        import torch

        kwargs = {}
        if rtc_metadata:
            # Revalidate at the model boundary, including callers outside the
            # session. Never pass physical joint/gripper units to the denoiser.
            metadata = self.rtc_metadata(rtc_metadata["guided_prefix"])
            batch = {**batch, "action": torch.from_numpy(metadata["guided_prefix"]).unsqueeze(0)}
            kwargs = {
                "inference_delay": metadata["inference_delay"],
                "execution_horizon": metadata["execution_horizon"],
            }
        # Guided RTC's local autograd calculation cannot run in inference_mode.
        # The policy itself uses no_grad; RTCProcessor enables gradients locally.
        with torch.inference_mode(False), torch.no_grad():
            prepared = self.preprocessor(batch)
            if rtc_metadata:
                kwargs["prev_chunk_left_over"] = prepared.pop("action")
            predicted = self.policy.predict_action_chunk(prepared, **kwargs)
            return self.postprocessor(predicted)

    def warmup_query(self, *args, **kwargs):
        # The second warm-up exercises actual guided inference and its latency,
        # rather than timing another unconditioned first-chunk prediction.
        kwargs["rtc_metadata"] = self.rtc_metadata(self._warmup_chunk)
        result = self.query(*args, **kwargs)
        self._warmup_chunk = result[0][0].copy()
        return result


def validate_rtc_args(args):
    if not args.local_checkpoint:
        raise ValueError("Guided RTC requires --local-checkpoint")
    if not args.rtc or not args.async_inference:
        raise ValueError("This entry point requires RTC and asynchronous inference enabled")
    if args.pi_temporal_agg or args.action_interp:
        raise ValueError("Guided RTC requires temporal aggregation and action interpolation disabled")
    if args.rtc_soft_steps < 1:
        raise ValueError("rtc.soft_steps must be positive")
    if not np.isfinite(args.rtc_guidance_weight) or args.rtc_guidance_weight <= 0:
        raise ValueError("rtc.guidance_weight must be finite and positive")
    if args.blending_method != "none" and args.mixing_steps < 1:
        raise ValueError("Blending steps must be positive when blending is enabled")
    if args.live_startup_warmup_steps < 2:
        raise ValueError("Guided RTC requires at least two warm-up queries")


def main() -> int:
    parser = rollout.build_parser()
    parser.description = __doc__
    parser.set_defaults(config=str(REPO_ROOT / "pi_rollout/configs/piperx_pi05_rtc.yaml"))
    parser.add_argument("--rtc-guidance-weight", type=float, default=None)
    parser.add_argument("--rtc-soft-steps", type=int, default=None,
                        help="Soft guidance steps after the scheduled inference overlap")
    cli = parser.parse_args()
    if cli.persistent and cli.dry_run:
        parser.error("--persistent is for live runs; omit it for --dry-run")
    if cli.rtc_prefix_steps is not None:
        parser.error("--rtc-prefix-steps is for remote/trained RTC; use --rtc-soft-steps here")
    args = rollout.load_pi05_args(cli.config, cli)
    rtc = (yaml.safe_load(Path(cli.config).read_text()) or {}).get("rtc", {})
    if rtc.get("mode", "guided") != "guided":
        parser.error("This entry point supports rtc.mode: guided only")
    args.rtc_guidance_weight = (
        cli.rtc_guidance_weight if cli.rtc_guidance_weight is not None else float(rtc.get("guidance_weight", 10.0))
    )
    args.rtc_soft_steps = (
        cli.rtc_soft_steps if cli.rtc_soft_steps is not None else int(rtc.get("soft_steps", 5))
    )
    validate_rtc_args(args)
    args._local_runtime_factory = GuidedRTCPi05Runtime
    print(
        f"[Pi0.5 RTC] guided mode; execution={args.query_frequency}, "
        f"overlap={args.async_prefetch_steps}, soft={args.rtc_soft_steps}, "
        f"blending={args.blending_method}/{args.mixing_steps}; "
        f"timeout={args.inference_timeout_ms} ms",
        flush=True,
    )
    return rollout.execute_rollout(args, dry_run=cli.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
