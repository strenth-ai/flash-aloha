#!/usr/bin/env python3
"""Standard synchronous Pi0.5 rollout for the local masked PiperX checkpoint.

Match LeRobot's select_action queue semantics: predict a chunk, execute its
first n_action_steps in order, then predict again from a fresh observation.
The shared runner owns the queue, camera masking, controls, and hardware hold.
There is no asynchronous inference, skipped prefix, blending, or RTC.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_rollout import pi05_rollout as rollout


def main() -> int:
    parser = rollout.build_parser()
    parser.description = __doc__
    parser.set_defaults(
        config=str(REPO_ROOT / "pi_rollout/configs/piperx_pi05_local.yaml"),
        rtc=False,
        blending_method="none",
        mixing_steps=0,
        temporal_agg=False,
        action_interp=False,
    )
    cli = parser.parse_args()
    if not cli.local_checkpoint:
        parser.error("--local-checkpoint is required")
    if cli.persistent and cli.dry_run:
        parser.error("--persistent requires live mode")
    if cli.rtc or cli.blending_method != "none" or cli.mixing_steps != 0:
        parser.error("Standard rollout requires RTC and blending disabled")
    if cli.temporal_agg or cli.action_interp:
        parser.error("Standard rollout requires temporal aggregation and action interpolation disabled")

    checkpoint = Path(cli.local_checkpoint).expanduser()
    saved = json.loads((checkpoint / "config.json").read_text())
    steps = saved.get("n_action_steps")
    horizon = saved.get("chunk_size")
    if saved.get("type") != "pi05":
        parser.error("--local-checkpoint must point to a Pi0.5 checkpoint")
    if type(steps) is not int or type(horizon) is not int or not 0 < steps <= horizon:
        parser.error("Checkpoint needs 0 < n_action_steps <= chunk_size")
    # The shared local adapter validates the existing full-horizon checkpoint.
    if steps != horizon:
        parser.error("The local PiperX adapter requires n_action_steps == chunk_size")

    args = rollout.load_pi05_args(cli.config, cli)
    args.query_frequency = args.first_chunk_size = steps
    args.async_inference = False
    args.async_prefetch_steps = 0
    args.inference_timeout_ms = None
    print(
        f"[Standard Pi0.5] synchronous; {steps} actions per prediction at {args.fps} Hz; "
        "no overlap, blending, or RTC. Inference holds the latest target.",
        flush=True,
    )
    return rollout.execute_rollout(args, dry_run=cli.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
