#!/usr/bin/env python3
"""Local PiperX rollout using LeRobot's RTC engine and native dispatch loop.

LeRobot owns refill timing, measured-delay alignment, queue replacement, pacing,
and bounded waiting. No Flash-Aloha chunk scheduler or extra blending is used.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import logging
import math
from pathlib import Path
from queue import Empty
import sys
import time
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pi_rollout import pi05_rollout as rollout
from pi_rollout.local_pi05 import LocalPi05Runtime, discover_local_raw_episodes


class StandardRTCRuntime(LocalPi05Runtime):
    """Reuse checkpoint validation/loading; let LeRobot configure guided RTC."""

    def configure_policy(self, config):
        config.rtc_config = self.args.rtc_engine_config.rtc


class PiperRTCBridge:
    """Translate our captured BGR images and 7D state to LeRobot observations."""

    robot_type = "piperx"
    supports_command_hold = True
    supports_position_hold = False

    def __init__(self, runtime):
        from utils.masking import Masker

        self.names = [*(f"joint_{i}.pos" for i in range(1, 7)), "gripper.pos"]
        self.velocity_names = [name.replace(".pos", ".vel") for name in self.names]
        self.action_features = dict.fromkeys(self.names, float)
        self.observation_time = None
        self.supports_hold = False
        self.cameras = runtime.cameras
        self.masker = Masker(runtime.args.masking_strategy, runtime.args.masking_config)
        self.features = {
            "observation.state": {"dtype": "float32", "shape": (7,), "names": self.names},
            "observation.velocity": {"dtype": "float32", "shape": (7,), "names": self.velocity_names},
            "action": {"dtype": "float32", "shape": (7,), "names": self.names},
            **{f"observation.images.{name}": {
                "dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"],
            } for name in self.cameras},
        }

    def configure_hold(self):
        # dispatch_tick receives the caller's hold callback; the worker never sends motors.
        self.supports_hold = True

    def observation(self, captured):
        from contracts.standard_image_processing import convert_color

        qpos = np.asarray(captured.qpos, dtype=np.float32)
        qvel = np.asarray(captured.qvel, dtype=np.float32)
        if qpos.shape != (7,) or qvel.shape != (7,) or not np.isfinite([qpos, qvel]).all():
            raise ValueError("PiperX position and velocity must be finite 7D vectors")
        images, _ = self.masker.mask(captured.images, qpos)
        values = {**dict(zip(self.names, qpos)), **dict(zip(self.velocity_names, qvel))}
        for name in self.cameras:
            frame = np.asarray(images[name])
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError(f"{name} must be native 480x640 BGR uint8")
            values[name] = convert_color(frame, "BGR", "RGB")
        # Retain the oldest source timestamp, including time spent masking.
        camera_times = [item["capture_timestamp"] for item in
                        getattr(captured, "camera_observation", {}).get("cameras", {}).values()]
        self.observation_time = min([captured.robot_timestamp, *camera_times])
        return values


class RTCShutdownError(RuntimeError):
    """A worker still owns the policy, so persistent reuse must stop."""


class StandardRTCSession:
    def __init__(self, runtime):
        from lerobot.inference import RTCInferenceEngine
        from lerobot.utils.action_interpolator import ActionInterpolator

        runtime.reset()
        self.bridge = PiperRTCBridge(runtime)
        config = runtime.args.rtc_engine_config
        self.engine = RTCInferenceEngine(
            policy=runtime.policy, preprocessor=runtime.preprocessor, postprocessor=runtime.postprocessor,
            robot_wrapper=self.bridge, rtc_config=config.rtc, dataset_features=self.bridge.features,
            task=runtime.args.prompt, fps=runtime.args.fps, device=runtime.args.device,
            rtc_queue_threshold=config.queue_threshold,
            max_observation_age_s=config.max_observation_age_s,
            action_timeout_s=config.action_timeout_s, startup_timeout_s=config.startup_timeout_s,
            action_starvation_grace_s=config.action_starvation_grace_s,
        )
        # LeRobot's dispatcher requires this object; multiplier=1 passes targets unchanged.
        self.interpolator = ActionInterpolator(multiplier=1)

    def start(self):
        self.engine.start()

    def pause(self):
        self.engine.pause()
        self.engine.reset()
        self.interpolator.reset()

    def resume(self):
        self.engine.resume()

    def tick(self, observation, *, send, hold):
        from lerobot.inference import dispatch_tick

        self.engine.notify_observation(self.bridge.observation(observation))
        target = dispatch_tick(self.engine, self.interpolator, send=send, hold=hold)
        if target is None:
            hold()
        if self.engine.failed:
            raise RuntimeError(f"LeRobot RTC failed: {self.engine.failure_traceback}")
        return target

    def close(self):
        # Upstream stop has a bounded join. Never reuse weights if its worker is still alive.
        thread = self.engine._rtc_thread
        self.engine.stop()
        if thread is not None and thread.is_alive():
            raise RTCShutdownError("RTC worker is still running; restart the launcher before another run")


def run_live(runtime, inputs):
    from camera_utils.capture import acquire_camera_readers
    from hardware.arm_factory import build_arms
    from hardware.runtime import HardwareRuntime
    from inference.inference_direct import RuntimeArms, idle_hold
    from inference.shared_hardware import validate_start_action

    args = runtime.args
    with ExitStack() as cleanup:
        hardware = HardwareRuntime(build_arms(args._yaml_task.as_dict()["robot"]))
        cleanup.callback(hardware.close)
        hardware.require_policy(runtime.hardware_metadata)
        cameras = acquire_camera_readers(runtime.cameras, timeout=15)
        cleanup.callback(cameras.close)
        arms = RuntimeArms(hardware)
        session = StandardRTCSession(runtime)

        def stop_session():
            if arms.last_target is None:
                session.close()
            else:
                with idle_hold(arms):
                    session.close()

        cleanup.callback(stop_session)
        with rollout.rollout_failure_exit(hardware, home_requested=lambda: False):
            arms.connect_and_hold()
            validate_start_action(hardware, arms.last_target.reshape(1, -1))
            session.start()
            print("[Standard RTC] Current measured pose is the start pose. c: start/pause, q: stop, x: exit")
            paused, executed = True, 0

            def send(target):
                values = target.detach().cpu().numpy().astype(np.float32, copy=True)
                if values.shape != (7,) or not np.isfinite(values).all():
                    raise ValueError("RTC returned an invalid PiperX target")
                arms.submit(values)

            def hold():
                arms.submit(arms.last_target.copy())

            while executed < args.max_timesteps:
                begin = time.monotonic()
                try:
                    key = inputs.get_nowait()
                except Empty:
                    key = None
                if key in ("q", "x"):
                    session.pause()
                    return key
                if key == "\x03":
                    raise KeyboardInterrupt
                if key == "c":
                    paused = not paused
                    (session.pause if paused else session.resume)()
                if paused:
                    hold()
                else:
                    observation = hardware.capture(runtime.cameras, include_images=True)
                    if session.tick(observation, send=send, hold=hold) is not None:
                        executed += 1
                rollout.wait_until_loop_deadline(begin, hardware.interval_s)
            session.pause()
            print(f"[Standard RTC] Finished {executed} dispatched targets")


def run_dry_run(runtime):
    """Replay recorded observations in real time through the actual RTC engine; no hardware."""
    args = runtime.args
    paths = discover_local_raw_episodes(args.dry_run_dataset_dir or runtime.task["dataset_dir"], args.fps)
    session = StandardRTCSession(runtime)
    sent = 0
    try:
        with rollout.open_episode(paths[0]) as episode:
            positions = rollout.read_robot_array(episode, "observations/qpos", 7)
            velocities = rollout.read_robot_array(episode, "observations/qvel", 7)
            session.start()
            session.resume()
            for row in range(min(len(positions), args.async_dry_run_steps)):
                begin = time.monotonic()
                observation = SimpleNamespace(
                    qpos=positions[row], qvel=velocities[row], robot_timestamp=begin,
                    images=episode.frame_bundle(row, runtime.cameras),
                )
                if session.tick(observation, send=lambda target: None, hold=lambda: None) is not None:
                    sent += 1
                rollout.wait_until_loop_deadline(begin, 1 / args.fps)
        if not sent:
            raise RuntimeError("Dry run ended before RTC produced targets; increase --dry-run-steps")
        print(f"[Standard RTC Dry Run] {sent} targets; no robot commands")
    finally:
        session.close()


def parse_args(argv=None):
    from lerobot.configs import RTCAttentionSchedule
    from lerobot.inference import RTCInferenceConfig
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    defaults = RTCInferenceConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-checkpoint", required=True)
    parser.add_argument("--checkpoint-fps", type=float, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument("--max-timesteps", type=int, default=900)
    parser.add_argument("--execution-horizon", type=int, default=defaults.rtc.execution_horizon)
    parser.add_argument("--queue-threshold", type=int, default=defaults.queue_threshold)
    parser.add_argument("--guidance-weight", type=float, default=defaults.rtc.max_guidance_weight)
    parser.add_argument("--attention-schedule", choices=[item.name for item in RTCAttentionSchedule],
                        default=defaults.rtc.prefix_attention_schedule.name)
    parser.add_argument("--masking-config", default=str(REPO_ROOT / "calibration/masking/piperx/masking.tuned.yaml"))
    parser.add_argument("--action-timeout-s", type=float, default=defaults.action_timeout_s)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-steps", type=int, default=180)
    parser.add_argument("--dry-run-dataset-dir", default=None)
    cli = parser.parse_args(argv)
    if cli.persistent and cli.dry_run:
        parser.error("--persistent requires live mode")
    saved = json.loads((Path(cli.local_checkpoint).expanduser() / "config.json").read_text())
    horizon = saved.get("chunk_size", 0)
    if type(horizon) is not int or not 0 < cli.execution_horizon <= horizon:
        parser.error("--execution-horizon must be positive and fit the checkpoint chunk_size")
    if not 0 <= cli.queue_threshold <= horizon:
        parser.error("--queue-threshold must be between 0 and chunk_size")
    if cli.max_timesteps < 1 or cli.dry_run_steps < 1:
        parser.error("Action and dry-run step limits must be positive")
    if not math.isfinite(cli.guidance_weight) or cli.guidance_weight <= 0:
        parser.error("--guidance-weight must be finite and positive")
    if not math.isfinite(cli.action_timeout_s) or cli.action_timeout_s <= 0:
        parser.error("--action-timeout-s must be finite and positive")

    # Reuse the local checkpoint/robot/image contract, never its scheduler.
    common_cli = rollout.build_parser().parse_args([])
    for name in ("local_checkpoint", "checkpoint_fps", "prompt", "device", "persistent",
                 "max_timesteps", "masking_config", "dry_run_steps", "dry_run_dataset_dir"):
        setattr(common_cli, name, getattr(cli, name))
    common_cli.rtc = common_cli.temporal_agg = common_cli.action_interp = False
    common_cli.blending_method, common_cli.mixing_steps = "none", 0
    args = rollout.load_pi05_args(REPO_ROOT / "pi_rollout/configs/piperx_pi05_local.yaml", common_cli)
    args.query_frequency = args.first_chunk_size = horizon
    args.async_inference, args.async_prefetch_steps = False, 0
    args.inference_timeout_ms = None
    args.rtc_engine_config = RTCInferenceConfig(
        rtc=RTCConfig(enabled=True, mode="guided", execution_horizon=cli.execution_horizon,
                      max_guidance_weight=cli.guidance_weight,
                      prefix_attention_schedule=RTCAttentionSchedule[cli.attention_schedule]),
        queue_threshold=cli.queue_threshold, action_timeout_s=cli.action_timeout_s,
    )
    args.dry_run = cli.dry_run
    return args


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    runtime = StandardRTCRuntime(args)
    if args.dry_run:
        run_dry_run(runtime)
        return 0
    with rollout.rollout_controls() as inputs:
        while True:
            if args.persistent:
                print("[Standard RTC] Policy loaded. r: new run, q/x: exit")
                key = inputs.get()
                if key in ("q", "x", "\x03"):
                    return 0
                if key != "r":
                    continue
            try:
                result = run_live(runtime, inputs)
            except RTCShutdownError:
                raise
            except (Exception, KeyboardInterrupt):
                if not args.persistent:
                    raise
                logging.exception("Run stopped; weights remain loaded. Fix the issue before pressing r.")
                result = None
            if not args.persistent or result == "x":
                return 0
            while True:
                try:
                    if inputs.get_nowait() in ("q", "x", "\x03"):
                        return 0
                except Empty:
                    break


if __name__ == "__main__":
    raise SystemExit(main())
