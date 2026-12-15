#!/usr/bin/env python3
"""Smoothed local and remote Pi0.5 rollout runner.

Reuses the shared capture, image-contract, transport, and recording modules
from ``src/`` while keeping all new Pi0.5 smoothing logic under ``pi_rollout/``.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Empty, Queue
import sys
import threading
import time
import traceback
from types import SimpleNamespace
import uuid

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
KDL_ROOT = SRC_ROOT / "kdl_parser" / "kdl_parser_py"
for path in (str(REPO_ROOT), str(SRC_ROOT), str(KDL_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from inference import policy_chunks
from inference.inference_remote import (
    OPENPI_MAX_RTC_PREFIX_STEPS,
    PolicyRuntime,
    discover_episodes,
    open_episode,
    read_robot_array,
    row_metadata,
)
from inference.policy_transport import WebsocketOpenPIClient, timing_now, wait_until_loop_deadline
from pi_rollout.smoothing import (
    ActionGapInterpolator,
    BLENDING_METHODS,
    TEMPORAL_AGG_DECAY_K,
    TemporalAggregator,
    blend_actions,
    blend_rtc_boundary,
    bridge_from_command,
)


def _gripper_column(chunk: np.ndarray) -> np.ndarray | None:
    """Gripper motor values along a chunk. Shape is (1, steps, dim) or (steps, dim)."""
    values = np.asarray(chunk, dtype=float)
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 2 or values.shape[1] < 7:
        return None
    return values[:, 6]


def _format_gripper(values: np.ndarray) -> str:
    return " ".join(f"{value:+.3f}" for value in values)


def log_gripper_prediction(chunk: np.ndarray, *, query_index: int, play_start: int, play_end: int, label: str) -> None:
    """Print the gripper series, executed slice, and predicted arm-joint motion."""
    grip = _gripper_column(chunk)
    if grip is None:
        print(f"[Pi0.5] gripper query={query_index} {label}: no gripper column in shape {np.asarray(chunk).shape}")
        return
    start = min(max(0, play_start), grip.size)
    end = min(max(start, play_end), grip.size)
    play = grip[start:end]
    play_min = f"{play.min():+.3f}" if play.size else "none"
    play_max = f"{play.max():+.3f}" if play.size else "none"
    joints = np.asarray(chunk).reshape(-1, np.asarray(chunk).shape[-1])[:, :6]
    span_deg = " ".join(f"{value:.2f}" for value in np.rad2deg(np.ptp(joints, axis=0)))
    print(f"[Pi0.5] joints query={query_index} {label} span_deg=[{span_deg}]")
    print(
        f"[Pi0.5] gripper query={query_index} {label} native_units "
        f"full[{grip.size}] min={grip.min():+.3f} max={grip.max():+.3f} "
        f"play[{start}:{end}] min={play_min} max={play_max}"
    )
    print(f"[Pi0.5] gripper query={query_index} {label} full {_format_gripper(grip)}")
    if play.size:
        print(f"[Pi0.5] gripper query={query_index} {label} play {_format_gripper(play)}")


def _apply_chunk_blending(
    prev_actions: np.ndarray,
    new_actions: np.ndarray,
    *,
    elapsed_in_prev: int,
    prev_chunk_start: int,
    new_chunk_start: int,
    mixing_steps: int,
    blending_method: str,
    rtc_enabled: bool,
    rtc_boundary: int,
) -> np.ndarray:
    """Apply RTC boundary crossfade or standard chunk blending on handoff."""
    if blending_method == "none" or mixing_steps <= 0:
        return new_actions
    if rtc_enabled:
        prev_next_index = int(elapsed_in_prev) + int(prev_chunk_start)
        if (
            prev_next_index + rtc_boundary + mixing_steps <= prev_actions.shape[1]
            and rtc_boundary + mixing_steps <= new_actions.shape[1]
        ):
            return blend_rtc_boundary(
                prev_actions,
                new_actions,
                prev_next_index=prev_next_index,
                boundary=rtc_boundary,
                steps=mixing_steps,
                interp_type=blending_method,
            )
    return blend_actions(
        prev_actions,
        new_actions,
        mixing_steps=mixing_steps,
        query_frequency=elapsed_in_prev,
        prev_chunk_start_index=prev_chunk_start,
        new_chunk_start_index=new_chunk_start,
        interp_type=blending_method,
    )


class SmoothedPolicySession:
    """Pi0.5 session with chunk blending, RTC blending, and temporal aggregation."""

    def __init__(
        self,
        runtime: PolicyRuntime,
        *,
        blending_method: str = "sigmoid",
        mixing_steps: int = 5,
        temporal_agg: bool = False,
        temporal_agg_k: float = TEMPORAL_AGG_DECAY_K,
        action_interp: bool = False,
        masking_strategy: str | None = None,
        masking_config: str | Path | None = None,
    ) -> None:
        if blending_method not in BLENDING_METHODS:
            raise ValueError(f"blending_method must be one of {BLENDING_METHODS}, got {blending_method!r}")
        if mixing_steps < 0:
            raise ValueError("mixing_steps must be nonnegative")
        if temporal_agg:
            if runtime.args.rtc:
                raise ValueError("Temporal aggregation cannot be combined with RTC; disable rtc to use temporal_agg")
            if blending_method != "none":
                raise ValueError("Temporal aggregation replaces chunk blending; set blending_method='none'")

        self.runtime = runtime
        self.args = runtime.args
        self.debug = getattr(self.args, "_debug_recorder", None)
        self.blending_method = blending_method
        self.mixing_steps = int(mixing_steps)
        self.temporal_agg = bool(temporal_agg)
        self.temporal_agg_k = float(temporal_agg_k)
        self.action_interp = bool(action_interp)

        self.worker = None
        if self.args.async_inference and not self.temporal_agg:
            policy_chunks.validate_async_window(
                self.args.query_frequency, self.args.async_prefetch_steps, runtime.horizon
            )
            self.worker = policy_chunks.AsyncOpenPIQueryWorker(
                policy_client=runtime.client,
                timing_stats=runtime.timing,
                query_actions=runtime.query,
                max_delay_s=policy_chunks.inference_timeout_s(self.args),
            )

        self.aggregator = (
            TemporalAggregator(
                num_queries=int(runtime.horizon),
                max_timesteps=int(self.args.max_timesteps),
                action_dim=int(runtime.action_dim),
                decay_k=self.temporal_agg_k,
            )
            if self.temporal_agg
            else None
        )
        self.gap_interpolator = (
            ActionGapInterpolator(is_double_arm=not runtime.task["single_arm"])
            if self.action_interp
            else None
        )
        self.masker = None
        if masking_strategy:
            from utils.masking import Masker

            self.masker = Masker(masking_strategy, masking_config)
        self.generation = 0
        self.reset()
        if self.worker:
            self.worker.start()

    def reset(self) -> None:
        self.generation += 1
        if self.worker:
            self.worker.reset()
        if hasattr(self.runtime, "reset"):
            self.runtime.reset()
        if self.aggregator:
            self.aggregator.reset()
        self.actions = None
        self.full_actions = None
        self.pending = None
        self.step = 0
        self.chunk_step = 0
        self.chunk_start = 0
        self.update_step = 0
        self.queries = 0
        self.prev_action = None
        self.prev_prev_action = None
        self.waiting_for_chunk = False
        if self.debug is not None:
            self.debug.reset(self.generation)

    def _log_prediction(self, chunk, *, query_index, play_start, play_end, label,
                        query_qpos=None, observed_at_step=None):
        if self.debug is None:
            log_gripper_prediction(chunk, query_index=query_index, play_start=play_start,
                                   play_end=play_end, label=label)
        else:
            self.debug.prediction(chunk, generation=self.generation, query_index=query_index,
                                  step=self.step, play_start=play_start, play_end=play_end,
                                  query_qpos=query_qpos, observed_at_step=observed_at_step)

    def close(self) -> None:
        if self.worker:
            # A retry must never share the model with a worker from the previous run.
            self.worker.reset()
            self.worker.stop(timeout=None if getattr(self.args, "persistent", False) else 2.0)

    def _merge_with_blending(
        self,
        new_chunk: np.ndarray,
        new_chunk_start: int,
        elapsed_in_prev: int,
        *,
        rtc_boundary: int = 0,
    ) -> np.ndarray:
        prev_plan = self.full_actions if self.full_actions is not None else self.actions
        if prev_plan is None:
            return new_chunk
        if (not self.args.rtc and self.prev_action is not None
                and elapsed_in_prev + self.chunk_start + self.mixing_steps > prev_plan.shape[1]):
            # A 25+25 handoff exhausts a 50-action horizon. Bridge from the
            # command being held, never old executed trajectory indices.
            return bridge_from_command(
                new_chunk, self.prev_action, self.prev_prev_action,
                steps=self.mixing_steps, interp_type=self.blending_method,
            )
        return _apply_chunk_blending(
            prev_plan,
            new_chunk,
            elapsed_in_prev=elapsed_in_prev,
            prev_chunk_start=self.chunk_start,
            new_chunk_start=new_chunk_start,
            mixing_steps=self.mixing_steps,
            blending_method=self.blending_method,
            rtc_enabled=bool(self.args.rtc),
            rtc_boundary=rtc_boundary,
        )

    def _policy_inputs(self, observation) -> tuple[dict[str, np.ndarray], np.ndarray]:
        images, qpos = (
            (observation.images, observation.qpos)
            if self.masker is None else self.masker.mask(observation.images, observation.qpos)
        )
        if hasattr(self.runtime, "policy_inputs"):
            images = self.runtime.policy_inputs(observation, images)
        return images, qpos

    def tick(self, observe, prompt: str) -> np.ndarray | None:
        if self.temporal_agg:
            observation = observe()
            images, qpos = self._policy_inputs(observation)
            actions, _, _ = self.runtime.query(
                self.runtime.client,
                images,
                qpos,
                prompt,
                query_index=self.queries,
                rtc_metadata={},
            )
            self._log_prediction(
                actions, query_index=self.queries, play_start=0, play_end=1, label="predicted",
                query_qpos=qpos, observed_at_step=self.step,
            )
            self.queries += 1
            self.aggregator.add_chunk(self.step, actions)
            return self.aggregator.select(self.step)

        if self.worker:
            self.pending = policy_chunks.poll_async_result(
                self.worker,
                self.pending,
                current_chunk_step=self.chunk_step,
                log_prefix="[Pi0.5]",
                expected_goal_generation=self.generation,
            )
            if self.actions is None and self.pending is not None:
                raw_chunk = np.asarray(self.pending["action_chunk"])
                self._log_prediction(
                    raw_chunk,
                    query_index=int(self.pending["query_index"]),
                    play_start=0,
                    play_end=self.args.query_frequency,
                    label="predicted",
                    query_qpos=self.pending.get("query_qpos"),
                    observed_at_step=self.pending.get("submit_rollout_index"),
                )
                self.full_actions = raw_chunk.copy()
                self.actions, self.chunk_start = policy_chunks.merge_sync_openpi_chunk(
                    new_action_chunk=raw_chunk,
                    current_chunk_size=self.args.query_frequency,
                )
                self.pending = None
                self.update_step = self.step
            elif self.actions is not None and self.pending is not None:
                prev_chunk_start = self.chunk_start
                prev_update_step = self.update_step
                raw_new = np.asarray(self.pending["action_chunk"])
                query_index = int(self.pending["query_index"])
                (
                    pending_after,
                    merged_actions,
                    merged_start,
                    merged_update_step,
                    merged_chunk_step,
                    *_,
                ) = policy_chunks.maybe_merge_async_result(
                    self.args,
                    pending_async_result=self.pending,
                    all_actions=self.actions,
                    t=self.step,
                    current_chunk_step=self.chunk_step,
                    current_chunk_update_t=prev_update_step,
                    current_chunk_start_index=prev_chunk_start,
                    async_prefetch_steps=self.args.async_prefetch_steps,
                    timing_stats=self.runtime.timing,
                    log_prefix="[Pi0.5]",
                )
                if merged_update_step != prev_update_step:
                    self._log_prediction(
                        raw_new,
                        query_index=query_index,
                        play_start=self.args.async_prefetch_steps,
                        play_end=self.args.async_prefetch_steps + self.args.query_frequency,
                        label="predicted",
                        query_qpos=self.pending.get("query_qpos"),
                        observed_at_step=self.pending.get("submit_rollout_index"),
                    )
                    rtc_boundary = policy_chunks.rtc_prefix_length(self.pending.get("rtc_metadata"))
                    elapsed = self.step - prev_update_step
                    merged_actions = self._merge_with_blending(
                        merged_actions,
                        merged_start,
                        elapsed_in_prev=elapsed,
                        rtc_boundary=rtc_boundary,
                    )
                    # Chunk steps now start after the skipped prefix, including for blending/RTC.
                    self.full_actions = raw_new[:, self.args.async_prefetch_steps:].copy()
                    if self.args.rtc:
                        # Future conditioning must follow commands after blending,
                        # including when a new query starts before the fade ends.
                        self.full_actions[:, :merged_actions.shape[1]] = merged_actions
                self.pending = pending_after
                self.actions = merged_actions
                self.chunk_start = merged_start
                self.update_step = merged_update_step
                self.chunk_step = merged_chunk_step

            query = policy_chunks.should_submit_async_query(
                self.worker,
                all_actions=self.actions,
                pending_async_result=self.pending,
                current_chunk_step=self.chunk_step,
                current_chunk_start_index=self.chunk_start,
                async_prefetch_steps=self.args.async_prefetch_steps,
                force_submit=self.actions is None,
            )
        else:
            query = self.actions is None or self.step % self.args.query_frequency == 0

        if query:
            observation = observe()
            images, qpos = self._policy_inputs(observation)
            prefix = policy_chunks.get_unexecuted_chunk_suffix(
                self.full_actions if self.full_actions is not None else self.actions,
                current_chunk_step=self.chunk_step,
                current_chunk_start_index=self.chunk_start,
            )
            rtc = self.runtime.rtc_metadata(prefix)
            if self.worker:
                self.worker.submit(
                    image_dict=images,
                    qpos=qpos,
                    prompt=prompt,
                    query_index=self.queries,
                    submit_chunk_step=self.chunk_step,
                    submit_rollout_index=self.step,
                    rtc_metadata=rtc,
                    goal_generation=self.generation,
                )
            else:
                actions, _, _ = self.runtime.query(
                    self.runtime.client,
                    images,
                    qpos,
                    prompt,
                    query_index=self.queries,
                    rtc_metadata=rtc,
                )
                self._log_prediction(
                    actions,
                    query_index=self.queries,
                    play_start=0,
                    play_end=self.args.query_frequency,
                    label="predicted",
                    query_qpos=qpos, observed_at_step=self.step,
                )
                merged, next_start = policy_chunks.merge_sync_openpi_chunk(
                    new_action_chunk=actions,
                    current_chunk_size=self.args.query_frequency,
                )
                if self.actions is not None:
                    merged = self._merge_with_blending(
                        merged,
                        next_start,
                        elapsed_in_prev=self.step - self.update_step,
                        rtc_boundary=policy_chunks.rtc_prefix_length(rtc),
                    )
                self.full_actions = np.asarray(actions).copy()
                if self.args.rtc:
                    self.full_actions[:, :merged.shape[1]] = merged
                self.actions, self.chunk_start = merged, next_start
                self.update_step, self.chunk_step = self.step, 0
            self.queries += 1

        if self.actions is None:
            return None
        if (self.worker and self.worker.has_work_pending()
                and self.step - self.update_step + self.chunk_start >= self.actions.shape[1]):
            # The target is held while waiting; its old command velocity is no
            # longer a valid continuation at the next handoff.
            self.prev_prev_action = None
            if not self.waiting_for_chunk:
                print(
                    f"[Pi0.5] Waiting for inference; holding last target "
                    f"(request timeout {policy_chunks.inference_timeout_s(self.args) * 1000:.0f} ms)"
                )
                self.waiting_for_chunk = True
            return None
        self.waiting_for_chunk = False
        return policy_chunks.select_action_from_openpi_chunk(
            all_actions=self.actions,
            elapsed_from_chunk_update=self.step - self.update_step,
            chunk_start_index=self.chunk_start,
        )

    def build_gap_steps(self, action: np.ndarray, cur_qpos: np.ndarray) -> list[np.ndarray]:
        if self.gap_interpolator is None or self.prev_action is None or self.prev_prev_action is None:
            return []
        return self.gap_interpolator.build_steps(
            action, cur_qpos, self.prev_action, self.prev_prev_action
        )

    def committed(self, action: np.ndarray | None = None) -> None:
        if action is not None:
            self.prev_prev_action = self.prev_action
            self.prev_action = np.asarray(action, dtype=np.float32).copy()
        self.step += 1
        self.chunk_step += 1


def load_pi05_args(config_path: str | Path, cli_args: argparse.Namespace) -> argparse.Namespace:
    """Build a PolicyRuntime-compatible Namespace from YAML + CLI smoothing overrides."""
    from config.paths import INFERENCE_RAW_DIR, ROLLOUT_DIR, DAGGER_DIR
    from config.task_config import select_task_config

    doc = yaml.safe_load(Path(config_path).read_text()) or {}
    task_name = doc.get("task", "piperx_single")
    task = select_task_config(task_name, None)
    if task is None:
        raise ValueError(f"Unknown task {task_name!r}")
    exec_cfg = doc.get("execution", {})
    conn_cfg = doc.get("connection", {})
    blend_cfg = doc.get("blending", {})
    rtc_cfg = doc.get("rtc", {})
    smooth_cfg = doc.get("smoothing", {})
    rec_cfg = doc.get("recording", {})
    opts_cfg = doc.get("options", {})

    blending_method = cli_args.blending_method or blend_cfg.get("method", "sigmoid")
    mixing_steps = (
        cli_args.mixing_steps if cli_args.mixing_steps is not None else int(blend_cfg.get("steps", 5))
    )
    temporal_agg = bool(
        cli_args.temporal_agg if cli_args.temporal_agg is not None else smooth_cfg.get("temporal_agg", False)
    )
    temporal_agg_k = float(smooth_cfg.get("temporal_agg_k", TEMPORAL_AGG_DECAY_K))
    action_interp = bool(
        cli_args.action_interp if cli_args.action_interp is not None else smooth_cfg.get("action_interp", False)
    )
    masking_strategy = (
        cli_args.masking_strategy
        if getattr(cli_args, "masking_strategy", None) is not None
        else smooth_cfg.get("masking_strategy")
    )
    masking_config = (
        cli_args.masking_config
        if getattr(cli_args, "masking_config", None) is not None
        else smooth_cfg.get("masking_config")
    )
    if getattr(cli_args, "local_checkpoint", None):
        masking_strategy = masking_strategy or "end_effector"
        masking_config = masking_config or str(REPO_ROOT / "calibration/masking/piperx/masking.tuned.yaml")
    rtc_enabled = bool(cli_args.rtc if cli_args.rtc is not None else rtc_cfg.get("enabled", True))
    if temporal_agg and rtc_enabled:
        raise ValueError("Disable rtc when using temporal_agg")
    if temporal_agg and blending_method != "none":
        blending_method = "none"

    chunk_steps = int(exec_cfg.get("chunk_steps", 50))
    overlap_steps = int(exec_cfg.get("overlap_steps", 30))
    prefix_steps = int(cli_args.rtc_prefix_steps if cli_args.rtc_prefix_steps is not None else rtc_cfg.get("prefix_steps", 20))
    if prefix_steps > OPENPI_MAX_RTC_PREFIX_STEPS:
        raise ValueError(f"rtc prefix_steps {prefix_steps} exceeds OpenPI limit {OPENPI_MAX_RTC_PREFIX_STEPS}")

    return argparse.Namespace(
        task_name=task.name,
        task_config=None,
        _yaml_task=task,
        remote_host=cli_args.remote_host or conn_cfg.get("host", "localhost"),
        remote_port=int(cli_args.remote_port or conn_cfg.get("port", 8000)),
        api_key=cli_args.api_key,
        fps=task.control_freq,
        legacy_policy_fps=None,
        max_inference_delay_ms=None,
        inference_timeout_ms=exec_cfg.get("inference_timeout_ms"),
        query_frequency=chunk_steps,
        first_chunk_size=int(exec_cfg.get("first_chunk_steps", chunk_steps)),
        async_inference=bool(exec_cfg.get("async_inference", True)) and not temporal_agg,
        async_prefetch_steps=overlap_steps,
        rtc=rtc_enabled,
        rtc_prefix_steps=prefix_steps,
        prompt=cli_args.prompt or opts_cfg.get("prompt", ""),
        num_rollouts=int(cli_args.num_rollouts or opts_cfg.get("num_rollouts", 1)),
        max_timesteps=int(cli_args.max_timesteps or opts_cfg.get("max_timesteps", task.episode_steps)),
        timing=bool(opts_cfg.get("timing", False)),
        timing_interval=int(opts_cfg.get("timing_interval", 10)),
        dry_run_episodes=int(cli_args.dry_run_episodes),
        async_dry_run_steps=int(cli_args.dry_run_steps),
        dry_run_dataset_dir=cli_args.dry_run_dataset_dir,
        live_startup_warmup_steps=int(cli_args.warmup_steps),
        record_rollout=bool(rec_cfg.get("rollouts", False)),
        record_dagger_corrections=bool(rec_cfg.get("dagger", False)),
        eval=bool(rec_cfg.get("eval", False)),
        recording_data_dir=str(INFERENCE_RAW_DIR),
        rollout_dir=str(ROLLOUT_DIR),
        dagger_dir=str(DAGGER_DIR),
        blending_method=blending_method,
        mixing_steps=mixing_steps,
        pi_temporal_agg=temporal_agg,
        temporal_agg_k=temporal_agg_k,
        action_interp=action_interp,
        masking_strategy=masking_strategy,
        masking_config=masking_config,
        local_checkpoint=getattr(cli_args, "local_checkpoint", None),
        persistent=bool(getattr(cli_args, "persistent", False)),
        checkpoint_fps=getattr(cli_args, "checkpoint_fps", None),
        device=getattr(cli_args, "device", "cuda"),
        start_position_path=cli_args.start_position_path,
        debug=bool(getattr(cli_args, "debug", False)),
        debug_file=getattr(cli_args, "debug_file", "/tmp/pi05-rollout-debug.json"),
    )


def create_local_runtime(args):
    """Select the local backend while sharing capture, controls, and safe exit."""
    from pi_rollout.local_pi05 import LocalPi05Runtime

    return getattr(args, "_local_runtime_factory", LocalPi05Runtime)(args)


def run_dry_run(args: argparse.Namespace) -> None:
    """Exercise smoothed Pi0.5 scheduling against recorded episodes without hardware."""
    if args.local_checkpoint:
        runtime = create_local_runtime(args)
        client = runtime.client
    else:
        client = WebsocketOpenPIClient(args.remote_host, args.remote_port, args.api_key)
        runtime = PolicyRuntime(args, client)
    session = None
    try:
        directory = args.dry_run_dataset_dir or runtime.task["dataset_dir"]
        if args.local_checkpoint:
            from pi_rollout.local_pi05 import discover_local_raw_episodes
            paths = discover_local_raw_episodes(directory, args.fps)
        else:
            paths = discover_episodes(directory, args.fps)
        session = SmoothedPolicySession(
            runtime,
            blending_method=args.blending_method,
            mixing_steps=args.mixing_steps,
            temporal_agg=args.pi_temporal_agg,
            temporal_agg_k=args.temporal_agg_k,
            action_interp=args.action_interp,
            masking_strategy=args.masking_strategy,
            masking_config=args.masking_config,
        )
        for path in paths[: args.dry_run_episodes]:
            session.reset()
            with open_episode(path) as data:
                rows = read_robot_array(data, "observations/qpos", runtime.action_dim)
                velocities = (
                    read_robot_array(data, "observations/qvel", runtime.action_dim)
                    if args.local_checkpoint else None
                )
                if args.local_checkpoint:
                    warm = SimpleNamespace(
                        qpos=rows[0], qvel=velocities[0],
                        images=data.frame_bundle(0, runtime.cameras),
                    )
                    warm_images, warm_qpos = session._policy_inputs(warm)
                    warm_prompt = str(row_metadata(data, 0).get("openpi_prompt", args.prompt))
                    for index in range(args.live_startup_warmup_steps):
                        getattr(runtime, "warmup_query", runtime.query)(
                            client, warm_images, warm_qpos, warm_prompt,
                            query_index=index, rtc_metadata={})
                    session.reset()
                for row in range(min(len(rows), args.async_dry_run_steps)):
                    def observe():
                        return SimpleNamespace(
                            qpos=rows[row],
                            qvel=None if velocities is None else velocities[row],
                            images=data.frame_bundle(row, runtime.cameras),
                        )

                    action = session.tick(
                        observe, str(row_metadata(data, row).get("openpi_prompt", args.prompt))
                    )
                    if action is not None:
                        if not np.isfinite(action).all():
                            raise ValueError("Dry-run action is non-finite")
                        if session.debug is not None:
                            session.debug.target(action.reshape(-1), generation=session.generation,
                                                 step=session.step, kind="dry_run_no_hardware")
                        session.committed(action)
                    if args.async_inference:
                        time.sleep(1.0 / args.fps)
                if session.step == 0:
                    raise RuntimeError("Dry run produced no executable actions")
                print(f"[Pi0.5 Dry Run] {path}: {session.step} actions, {session.queries} queries")
    finally:
        if session:
            session.close()
        if not args.local_checkpoint:
            client._ws.close()


@contextmanager
def rollout_controls():
    """One terminal reader shared by all runs in a persistent session."""
    import os
    import select
    import termios
    import tty

    inputs: Queue[str] = Queue()
    stop = threading.Event()
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)

    def read_keys():
        while not stop.is_set():
            if not select.select([fd], [], [], 0.05)[0]:
                continue
            key = os.read(fd, 1)
            if not key:
                inputs.put("x")
                return
            inputs.put(key.decode("ascii", errors="ignore").lower())

    reader = threading.Thread(target=read_keys, daemon=True, name="pi05-rollout-controls")
    try:
        tty.setcbreak(fd)
        reader.start()
        yield inputs
    finally:
        stop.set()
        if reader.ident is not None:
            reader.join()
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def run_persistent(args: argparse.Namespace) -> None:
    """Keep local model weights resident while live runs are stopped or retried."""
    policy = create_local_runtime(args)
    with rollout_controls() as inputs:
        while True:
            debug = getattr(args, "_debug_recorder", None)
            if debug is not None:
                debug.set_phase("idle_menu")
            print("[Pi0.5] Policy loaded. r: new run, q/x: unload and quit")
            try:
                key = inputs.get()
            except KeyboardInterrupt:
                return
            if key in ("q", "x", "\x03"):
                return
            if key != "r":
                continue
            try:
                if run_live(args, policy=policy, inputs=inputs) == "x":
                    return
            except KeyboardInterrupt:
                print("[Pi0.5] Run interrupted; policy remains loaded")
            except Exception as exc:
                if debug is not None:
                    debug.record_error("run_failed", exc)
                traceback.print_exc()
                print("[Pi0.5] Run failed; policy remains loaded. Fix the issue, then press r.")
            # Keys typed during cleanup must not start another run.
            while True:
                try:
                    if inputs.get_nowait() in ("q", "x"):
                        return
                except Empty:
                    break


@contextmanager
def rollout_failure_exit(hardware, *, home_requested):
    """PiperX failures command zero immediately; other backends use damping exit."""
    from hardware.runtime import RuntimeDamping
    from hardware.safe_exit import QuitRequested, damping_exit, describe

    if any(arm.describe().backend != "piperx" for arm in hardware.arms.values()):
        with damping_exit(
            lambda: RuntimeDamping(hardware) if hardware.live_arms() else None,
            home_requested=home_requested,
        ):
            yield
        return
    try:
        yield
    except (QuitRequested, SystemExit, GeneratorExit):
        raise
    except BaseException as exc:
        if hardware.live_arms():
            print(f"[Safe exit] {describe(exc)} -> GO_TO_ZERO (speed 30, gripper closes)", flush=True)
            try:
                hardware.safe_stop(interval_s=.01)
            except BaseException as zero_error:
                detail = zero_error.__cause__ or zero_error
                print(f"[Safe exit] GO_TO_ZERO failed: {describe(detail)}", flush=True)
        raise


def run_live(args: argparse.Namespace, *, policy=None, inputs: Queue[str] | None = None) -> str | None:
    """Run smoothed Pi0.5 rollouts on configured hardware (reBot, PiperX, or ARX)."""
    from camera_utils.capture import acquire_camera_readers
    from contracts import capture_gc
    from hardware.arm_factory import build_arms
    from hardware.runtime import HardwareRuntime
    from inference import inference_direct as direct
    from inference.policy_warmup import warm_up
    from inference.shared_hardware import resolve_start_action, validate_start_action
    from recording.distributed_recording import DistributedRecorder, EpisodeRequest

    def home_requested() -> bool:
        while True:
            try:
                if inputs.get_nowait() == "h":
                    return True
            except Empty:
                return False

    def next_key() -> str | None:
        try:
            key = inputs.get_nowait()
        except Empty:
            return None
        if key == "\x03":
            raise KeyboardInterrupt
        return key

    with ExitStack() as cleanup:
        if args.local_checkpoint:
            if policy is None:
                policy = create_local_runtime(args)
            client = policy.client
            if args.async_inference and args.live_startup_warmup_steps < 2:
                raise ValueError("Local async rollout needs at least two warm-up queries")
        else:
            client = WebsocketOpenPIClient(args.remote_host, args.remote_port, args.api_key)
            cleanup.callback(client._ws.close)
            policy = PolicyRuntime(args, client)
        robot = args._yaml_task.as_dict()["robot"]
        hardware = HardwareRuntime(build_arms(robot))
        debug = getattr(args, "_debug_recorder", None)
        if debug is not None:
            if robot["type"] != "piperx":
                raise ValueError("Live --debug SDK/feedback capture currently requires the PiperX backend")
            debug.begin_run()
            for arm in hardware.arms.values():
                arm.set_debug_recorder(debug)
        hardware.require_policy(
            policy.hardware_metadata if args.local_checkpoint else client.server_metadata
        )
        if hardware.action_dim != policy.action_dim:
            raise ValueError("Policy dimensions differ from configured hardware")
        if args.local_checkpoint:
            start, start_options = None, {}
        else:
            start, start_options = resolve_start_action(args, policy.task["task_name"], robot["type"], hardware)
        if robot["type"] == "rebot":
            from hardware.backends.rebot import START_GRIPPER_STEP_RAD
            start_options = {**start_options, "max_gripper_step": START_GRIPPER_STEP_RAD}
        if start is not None:
            validate_start_action(hardware, start)
        session = SmoothedPolicySession(
            policy,
            blending_method=args.blending_method,
            mixing_steps=args.mixing_steps,
            temporal_agg=args.pi_temporal_agg,
            temporal_agg_k=args.temporal_agg_k,
            action_interp=args.action_interp,
            masking_strategy=args.masking_strategy,
            masking_config=args.masking_config,
        )
        cleanup.callback(session.close)
        # Previous runs leave preview images behind; wait on this run's timestamped cache.
        print(f"[Pi0.5] Waiting for fresh camera frames: {policy.cameras}", flush=True)
        camera_readers = acquire_camera_readers(policy.cameras, timeout=15)
        cleanup.callback(camera_readers.close)
        recorder = None
        if args.record_rollout or args.eval:
            recorder = DistributedRecorder(camera_names=policy.cameras, data_dir=args.recording_data_dir)
            cleanup.callback(recorder.close)

            def stop_unfinished_episode():
                # Runs before recorder.close. A success or operator stop has already
                # finalized the take; this only covers a crash that skipped that stop.
                if recorder.active_session_id:
                    recorder.stop_episode(
                        retained=True,
                        outputs={"rollout": {"requested": True, "decision": "failure"}},
                        incomplete=True,
                    )

            cleanup.callback(stop_unfinished_episode)
        cleanup.callback(hardware.close)
        arms = direct.RuntimeArms(hardware)
        dt = hardware.interval_s
        dual = len(hardware.arms) == 2

        def submit(target, kind):
            if debug is None:
                arms.submit(target)
            else:
                if kind.endswith("hold"):
                    debug.set_phase(kind)
                else:
                    debug.target(np.asarray(target).reshape(-1), generation=session.generation,
                                 step=session.step, kind=kind)
                with debug.command_scope(generation=session.generation, step=session.step, kind=kind):
                    arms.submit(target)

        def capture():
            return hardware.capture(policy.cameras, include_images=True)

        if inputs is None:
            inputs = cleanup.enter_context(rollout_controls())
        with rollout_failure_exit(hardware, home_requested=home_requested):
            arms.connect_and_hold()
            if args.local_checkpoint:
                # The operator approved the measured PiperX pose as this run's start pose.
                start = arms.last_target.reshape(1, -1).copy()
                validate_start_action(hardware, start)
                hold = start[0].copy()
                print("[Pi0.5] Using the current measured PiperX pose as the start pose")
            else:
                validate_start_action(hardware, start)
                direct.move_to_start_action(arms, {}, start, execution_dt=dt, is_double_arm=dual, **start_options)
                hold = capture().qpos.copy()
            with direct.idle_hold(arms):
                warm = capture()
                warm_images, warm_qpos = (
                    session._policy_inputs(warm)
                    if args.local_checkpoint else (warm.images, warm.qpos)
                )
                warm_checks = 0

                def check_warm_timing(timing):
                    nonlocal warm_checks
                    warm_checks += 1
                    # The first local query initializes CUDA; validate the next one.
                    if not args.local_checkpoint or warm_checks > 1:
                        timeout_s = policy_chunks.inference_timeout_s(args)
                        if timing["query_total"] >= timeout_s:
                            raise policy_chunks.InferenceDelayExceeded(
                                f"Warm-up request took {timing['query_total'] * 1000:.1f} ms; "
                                f"inference timeout is {timeout_s * 1000:.1f} ms."
                            )

                warm_up(
                    lambda index: getattr(policy, "warmup_query", policy.query)(
                        client, warm_images, warm_qpos, args.prompt,
                        query_index=index, rtc_metadata=policy.rtc_metadata(),
                    )[1],
                    args.live_startup_warmup_steps,
                    check=check_warm_timing if args.async_inference else None,
                )
            if args.persistent:
                print("[Pi0.5] Ready. c: start/pause, s/f: finish, q: stop run, x: quit launcher")
            elif args.local_checkpoint:
                print("[Pi0.5] Ready. c: start/pause, s/f: finish, q: quit; r resets between episodes")
            else:
                print("[Pi0.5] Ready. c: start/pause, s: success, f: failure, r: reset, q: quit")
            for rollout_index in range(args.num_rollouts):
                if rollout_index:
                    while True:
                        begin = timing_now()
                        key = next_key()
                        if key in ("q", "x"):
                            return key
                        if key in ("c", "r"):
                            break
                        arms.submit(hold)
                        wait_until_loop_deadline(begin, dt)
                    direct.return_to_start_with_open_grippers(
                        arms, {}, start, execution_dt=dt, is_double_arm=dual, **start_options
                    )
                    hold = arms.last_target.copy() if args.local_checkpoint else capture().qpos.copy()
                with direct.idle_hold(arms):
                    capture_gc.collect_idle()
                    session.reset()
                    if recorder:
                        from camera_utils.camera_settings_contract import snapshot_camera_settings

                        metadata = {
                            **hardware.recording_metadata(args.fps),
                            "camera_settings": snapshot_camera_settings(policy.cameras),
                            "task_name": policy.task["task_name"],
                            "openpi_prompt": args.prompt,
                        }
                        recorder.start_episode(
                            EpisodeRequest(
                                session_id=uuid.uuid4().hex,
                                data_dir=args.recording_data_dir,
                                camera_names=policy.cameras,
                                record_rollout=True,
                                record_dagger=False,
                                rollout_dir=args.rollout_dir,
                                rollout_task_name=policy.task["task_name"],
                                dagger_dir="",
                                dagger_task_name="",
                                dagger_camera_names=[],
                                is_double_arm=dual,
                                fps=args.fps,
                                eval_mode=bool(args.eval),
                                metadata=metadata,
                            ),
                            timeout=15,
                        )
                        recorder.pause(2)
                paused, executed, success, quit_requested = True, 0, False, False
                while executed < args.max_timesteps:
                    begin = timing_now()
                    key = next_key()
                    if key in ("q", "x"):
                        quit_requested = True
                        break
                    if key in ("s", "f"):
                        success = key == "s"
                        break
                    if key == "c":
                        paused = not paused
                        if args.local_checkpoint:
                            # Keep the last target refreshed while inference and recording drain.
                            with direct.idle_hold(arms):
                                session.reset()
                                if recorder:
                                    (recorder.pause if paused else recorder.resume)(2)
                        elif recorder:
                            (recorder.pause if paused else recorder.resume)(2)
                    if paused:
                        submit(hold, "paused_hold")
                    else:
                        latest_obs = None

                        def observe():
                            nonlocal latest_obs
                            latest_obs = capture()
                            return latest_obs

                        if args.local_checkpoint and session.worker is None:
                            with direct.idle_hold(arms):
                                action = session.tick(observe, args.prompt)
                        else:
                            action = session.tick(observe, args.prompt)
                        if action is None:
                            submit(hold, "inference_hold")
                        else:
                            if latest_obs is None:
                                latest_obs = capture()
                            for interp_step in session.build_gap_steps(action, latest_obs.qpos):
                                step_begin = timing_now()
                                submit(interp_step[0], "gap_interpolation")
                                wait_until_loop_deadline(step_begin, dt)
                            target = action[0]
                            if debug is None and args.local_checkpoint and session.chunk_step == 0:
                                commanded_deg = np.rad2deg(target[:6])
                                measured_deg = np.rad2deg(np.asarray(latest_obs.qpos).reshape(-1)[:6])
                                cmd_text = " ".join(f"{value:+.2f}" for value in commanded_deg)
                                measured_text = " ".join(f"{value:+.2f}" for value in measured_deg)
                                error_deg = float(np.max(np.abs(commanded_deg - measured_deg)))
                                print(
                                    f"[Pi0.5] joints step={session.step} cmd_deg=[{cmd_text}] "
                                    f"measured_deg=[{measured_text}] max_error_deg={error_deg:.3f}"
                                )
                            if debug is None:
                                measured_gripper = float(np.asarray(latest_obs.qpos).reshape(-1)[6])
                                print(
                                    f"[Pi0.5] gripper step={session.step} "
                                    f"cmd={float(target[6]):+.4f} measured={measured_gripper:+.4f}"
                                )
                            submit(target, "temporal_aggregation" if session.temporal_agg else "policy")
                            if args.local_checkpoint:
                                hold = np.asarray(target).copy()
                            if recorder:
                                recorder.append_sample(
                                    {**latest_obs.recording_fields(), "commanded_action": target}
                                )
                            session.committed(target)
                            executed += 1
                    wait_until_loop_deadline(begin, dt)
                if recorder and recorder.active_session_id:
                    if args.local_checkpoint:
                        with direct.idle_hold(arms):
                            recorder.stop_episode(
                                retained=True,
                                outputs={"rollout": {"requested": True, "decision": "success" if success else "failure"}},
                            )
                    else:
                        recorder.stop_episode(
                            retained=True,
                            outputs={"rollout": {"requested": True, "decision": "success" if success else "failure"}},
                        )
                if quit_requested:
                    return key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Rollout YAML; defaults to the local or remote PiperX profile for the selected backend",
    )
    parser.add_argument("--remote-host", default=None)
    parser.add_argument("--remote-port", type=int, default=None)
    parser.add_argument("--local-checkpoint", default=None, help="Load a LeRobot Pi0.5 checkpoint in this process")
    parser.add_argument("--persistent", action="store_true", help="Keep a local policy loaded between live runs and recoverable errors")
    parser.add_argument("--debug", action="store_true", help="Overwrite a latest-only action-chain JSON snapshot")
    parser.add_argument("--debug-file", default="/tmp/pi05-rollout-debug.json", help="Latest snapshot path for --debug")
    parser.add_argument("--checkpoint-fps", type=float, default=None, help="Assert the checkpoint training action rate; does not set rollout FPS")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--blending-method", choices=BLENDING_METHODS, default=None)
    parser.add_argument("--mixing-steps", type=int, default=None)
    parser.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rtc-prefix-steps", type=int, default=None)
    parser.add_argument("--temporal-agg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--action-interp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--masking-strategy", default=None)
    parser.add_argument("--masking-config", default=None)
    parser.add_argument("--num-rollouts", type=int, default=None)
    parser.add_argument("--max-timesteps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument(
        "--start-position-path",
        default="calibration/start_position.npz",
        help="Saved start pose for remote mode; local PiperX uses its current measured pose.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-episodes", type=int, default=1)
    parser.add_argument("--dry-run-steps", type=int, default=50)
    parser.add_argument("--dry-run-dataset-dir", default=None)
    return parser


def main() -> int:
    parser = build_parser()
    cli_args = parser.parse_args()
    if cli_args.persistent and (not cli_args.local_checkpoint or cli_args.dry_run):
        parser.error("--persistent requires --local-checkpoint and live mode")

    config_path = cli_args.config or REPO_ROOT / "pi_rollout" / "configs" / (
        "piperx_pi05_local.yaml" if cli_args.local_checkpoint else "piperx_pi05_remote.yaml"
    )
    args = load_pi05_args(config_path, cli_args)
    return execute_rollout(args, dry_run=cli_args.dry_run)


def execute_rollout(args, *, dry_run=False) -> int:
    """Run a configured backend with the common debug and cleanup lifecycle."""
    with ExitStack() as cleanup:
        if args.debug:
            from pi_rollout.debug_snapshot import DebugRecorder

            args._debug_recorder = DebugRecorder(args.debug_file)
            cleanup.callback(args._debug_recorder.close)
            print(f"[Pi0.5 Debug] Latest snapshot: {args._debug_recorder.path}", flush=True)
        try:
            if dry_run:
                run_dry_run(args)
            elif args.persistent:
                run_persistent(args)
            else:
                run_live(args)
        except Exception as exc:
            if args.debug:
                args._debug_recorder.record_error("rollout_failed", exc)
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
