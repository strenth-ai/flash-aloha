#!/usr/bin/env python3
"""Load one Pi0.5 policy and select a rollout strategy for each live run."""
from __future__ import annotations

from copy import copy
from pathlib import Path
from queue import Empty
import sys
import traceback

import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vendor.piper_sdk.piper_sdk import C_PiperInterface_V3

from pi_rollout import pi05_rollout as core
from pi_rollout import standard_rtc as native_rtc
from pi_rollout.combined.blend import BlendRollout
from pi_rollout.combined.rtc_blend import RTCBlendRollout
from pi_rollout.combined.shared_policy import SharedPolicy
from pi_rollout.combined.standard import StandardRollout
from pi_rollout.combined.standard_rtc import StandardRTCRollout
from eval.record_camera import CameraRecorder


STRATEGIES = {
    "1": StandardRollout(),
    "2": StandardRTCRollout(),
    "3": BlendRollout(),
    "4": RTCBlendRollout(),
}

def take_robot_zero():
    piper = C_PiperInterface_V3(can_name="can4")
    piper.ConnectPort()
    while( not piper.EnablePiper()):
        time.sleep(0.01)
    factor = 57295.7795 #1000*180/3.1415926
    position = [0,0,0,0,0,0,0]

    joint_0 = round(position[0]*factor)
    joint_1 = round(position[1]*factor)
    joint_2 = round(position[2]*factor)
    joint_3 = round(position[3]*factor)
    joint_4 = round(position[4]*factor)
    joint_5 = round(position[5]*factor)
    joint_6 = round(position[6]*1000*1000)
    piper.ModeCtrl(0x01, 0x01, 30, 0x00)
    piper.JointCtrl(joint_0, joint_1, joint_2, joint_3, joint_4, joint_5)
    piper.GripperCtrl(abs(joint_6), 1000, 0x01, 0)


def next_recording_path(strategy_name: str) -> Path:
    directory = REPO_ROOT / "eval" / strategy_name
    directory.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(path.stem.removeprefix("recording_"))
        for path in directory.glob("recording_*.mp4")
        if path.stem.removeprefix("recording_").isdigit()
    ]
    return directory / f"recording_{max(numbers, default=0) + 1}.mp4"


def ask_outcome(inputs) -> str:
    print("[Combined Pi0.5] Result? s: success | f: failure", flush=True)
    while True:
        key = inputs.get()
        if key == "s":
            return "success"
        if key == "f":
            return "failure"


def save_outcome(video_path: Path, outcome: str) -> Path:
    label_path = video_path.with_suffix(".txt")
    label_path.write_text(f"{outcome}\n")
    return label_path


def discard_recording(video_path: Path) -> None:
    video_path.unlink(missing_ok=True)
    video_path.with_suffix(".txt").unlink(missing_ok=True)


def main() -> int:
    parser = core.build_parser()
    parser.description = __doc__
    parser.add_argument("--camera-index", type=int, required=True)
    cli = parser.parse_args()
    if not cli.local_checkpoint:
        parser.error("--local-checkpoint is required")
    if cli.checkpoint_fps is None:
        parser.error("--checkpoint-fps is required")
    if not cli.prompt:
        parser.error("--prompt is required")
    if cli.dry_run:
        parser.error("The combined launcher supports live runs only")
    if cli.config:
        parser.error("The combined launcher owns the four strategy configurations")

    cli.persistent = True
    cli.num_rollouts = 1
    loader_cli = copy(cli)
    loader_cli.rtc = False
    loader_cli.blending_method = "none"
    loader_cli.mixing_steps = 0
    loader_cli.temporal_agg = False
    loader_cli.action_interp = False
    loader_args = core.load_pi05_args(
        REPO_ROOT / "pi_rollout/configs/piperx_pi05_local.yaml", loader_cli
    )
    shared = SharedPolicy(loader_args)

    with core.rollout_controls() as inputs:
        while True:
            print("[Combined Pi0.5] Policy loaded once")
            for key, strategy in STRATEGIES.items():
                print(f"  {key}: {strategy.label}")
            print("  5: take robot to zero")
            print("  q/x: unload and exit")
            key = inputs.get()
            if key in ("q", "x", "\x03"):
                return 0
            if key == "5":
                take_robot_zero()
                continue
            strategy = STRATEGIES.get(key)
            if strategy is None:
                continue
            recorder = None
            output = None
            recording_saved = False
            rollout_clean = False
            try:
                output = next_recording_path(strategy.name)
                recorder = CameraRecorder(cli.camera_index, str(output), record=True)
                print(f"[Combined Pi0.5] Recording {strategy.label}: {output}")
                result = strategy._run(shared, cli, inputs)
                rollout_clean = True
            except native_rtc.RTCShutdownError:
                raise
            except (Exception, KeyboardInterrupt):
                traceback.print_exc()
                print("[Combined Pi0.5] Run failed; shared policy remains loaded")
                result = None
            finally:
                if recorder is not None:
                    recorder.stop = True
                    try:
                        recorder.wait(timeout=2.0)
                        recording_saved = output.is_file() and output.stat().st_size > 0
                    except Exception:
                        traceback.print_exc()
                        print("[Combined Pi0.5] Camera recording failed")
                if output is not None and (not rollout_clean or not recording_saved):
                    discard_recording(output)
                    print(f"[Combined Pi0.5] Discarded recording: {output}")
            if rollout_clean and recording_saved:
                outcome = ask_outcome(inputs)
                label_path = save_outcome(output, outcome)
                print(f"[Combined Pi0.5] Saved result: {label_path}")
            if result == "x":
                return 0
            while True:
                try:
                    if inputs.get_nowait() in ("q", "x", "\x03"):
                        return 0
                except Empty:
                    break


if __name__ == "__main__":
    raise SystemExit(main())

