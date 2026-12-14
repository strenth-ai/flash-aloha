"""Real local LeRobot export/masking with synthetic raw streams; no hardware."""
import importlib.util
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
import zarr

from episode_fixtures import recorded_samples

ROOT = Path(__file__).resolve().parents[2]


def load_exporter(name):
    path = ROOT / "pi_training/examples/piperx" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def exporters(tmp_path, monkeypatch):
    raw = load_exporter("convert_to_lerobot_dataset")
    masked = load_exporter("convert_to_masked_dataset")
    for module in (raw, masked):
        monkeypatch.setattr(module, "HF_LEROBOT_HOME", tmp_path / "datasets")
    return raw, masked


def make_raw(root, count, offset):
    stamps = 100 + np.arange(count, dtype=float) / 60
    stamps[1::2] += 0.0005  # Preserve actual sampling jitter through both exports.
    samples = recorded_samples([
        SimpleNamespace(
            qpos=np.r_[np.full(6, offset + i / 100), 0.02],
            qvel=np.full(7, i / 10), timestamp=float(stamp),
            images={name: np.full((32, 48, 3), color, np.uint8) for name, color in (
                ("video_overhead", [25, 80, 180]), ("video_left", [170, 60, 15]))},
        ) for i, stamp in enumerate(stamps)
    ], fps=60)
    directory = Path(samples[0].episode_directory)
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(shutil.copytree(directory, root / f"take-{offset}"))
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["rollout_task_name"] = "pick up the blue box"
    manifest["metadata"]["robot_contract"] = {
        "robot_contract_version": 1, "arms": {"left": {"model": "PiperX"}}}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    for name in manifest["camera_names"]:
        path = directory / f"{name}.timing.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.update(frame_ready_timestamp=row["capture_timestamp"] + 0.0005,
                       buffer_flags=0x2000)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        group = zarr.open_group(str(directory / f"{name}.zarr"), mode="a")
        group.create_dataset("main_timestamps", data=stamps - 0.001)
        group.attrs["camera_configs"] = {
            "main": {"type": "rgb", "width": 48, "height": 32}}
    return samples, stamps - stamps[0]


def test_raw_export_and_masked_copy_preserve_data_and_episode_boundaries(exporters, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    raw, masking = exporters
    source_root = tmp_path / "raw"
    first, first_times = make_raw(source_root, 5, 0.1)
    second, second_times = make_raw(source_root, 4, 0.4)
    raw.main(source_root, "test/piperx")
    output = tmp_path / "datasets/test/piperx"
    source = LeRobotDataset("test/piperx", root=output, video_backend="pyav", return_uint8=True,
                           tolerance_s=0.5 / 60)
    assert source.num_episodes == 2 and source.num_frames == 9
    assert [ep["length"] for ep in source.meta.episodes] == [5, 4]
    info = json.loads((output / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["tolerance_s"] == pytest.approx(0.5 / 60)
    expected = first + second
    expected_times = np.r_[first_times, second_times].astype(np.float32)
    for i, sample in enumerate(expected):
        item = source[i]
        np.testing.assert_allclose(item["observation.state"], sample.qpos, rtol=0, atol=1e-7)
        np.testing.assert_allclose(item["observation.velocity"], sample.qvel, rtol=0, atol=1e-7)
        np.testing.assert_allclose(item["action"], sample.qpos, rtol=0, atol=1e-7)
        assert float(item["timestamp"]) == pytest.approx(expected_times[i], abs=1e-7)
        assert item["task"] == "pick up the blue box"
    # The source reader returns BGR. Exported videos must be native-size RGB.
    frame = source[0]["observation.images.video_overhead"].numpy()
    assert frame.shape == (3, 32, 48)
    assert frame[0].mean() > frame[2].mean() + 100

    mask_config = tmp_path / "masking.yaml"
    mask_config.write_text(yaml.safe_dump({"calibration": {
        "image_size": [48, 32], "urdf": "unused.urdf",
        "links": {"wrist": "link6", "end_effector": "gripper_base"},
        "overhead_camera": {"name": "video_overhead", "intrinsics": "unused.npy"},
        "arms": {"left": {"wrist_camera": "video_left", "intrinsics": "unused.npy",
                          "camera_on_end_effector": "unused.npy", "base_in_overhead": "unused.npz"}},
    }, "strategies": {"test": [{"region": {
        "camera": "overhead", "x": [0, 0.5], "y": [0, 1]}}]}}))
    masking.main(output, "test/piperx-masked", masking_strategy="test", masking_config=mask_config)
    masked = LeRobotDataset("test/piperx-masked", root=tmp_path / "datasets/test/piperx-masked",
                           video_backend="pyav", return_uint8=True, tolerance_s=0.5 / 60)
    assert masked.num_episodes == source.num_episodes and masked.num_frames == source.num_frames
    for i in range(source.num_frames):
        before, after = source[i], masked[i]
        for key in ("observation.state", "observation.velocity", "action", "timestamp",
                    "episode_index", "frame_index", "task_index"):
            np.testing.assert_array_equal(before[key], after[key])
        assert before["task"] == after["task"]
        overhead = after["observation.images.video_overhead"].numpy()
        assert overhead.shape == (3, 32, 48) and overhead[:, :, :20].max() < 8
        assert overhead[:, :, 30:].mean() > 60
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        raw.main(source_root, "test/piperx")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        masking.main(output, "test/piperx-masked", masking_strategy="test", masking_config=mask_config)


def test_old_dataset_format_is_rejected_without_modifying_it(exporters, tmp_path):
    _, masking = exporters
    source = tmp_path / "old"
    (source / "meta").mkdir(parents=True)
    info = source / "meta/info.json"
    original = json.dumps({"codebase_version": "v2.1", "fps": 60})
    info.write_text(original)
    with pytest.raises(ValueError, match="migrate a separate copy"):
        masking.main(source, "test/masked", masking_strategy="end_effector")
    assert info.read_text() == original
