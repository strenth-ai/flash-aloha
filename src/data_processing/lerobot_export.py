"""Shared LeRobot v3 export details for PiperX recordings and masked copies."""
from __future__ import annotations

import numpy as np


def save_episode_with_timestamps(dataset, timestamps) -> None:
    """Save captured timestamps rather than add_frame's generated i/fps values.

    LeRobot 0.7.1 rejects timestamp in add_frame. Its writer still accepts an
    episode buffer containing those timestamps when save_episode is called.
    Keep the adjustment here so both exporters use the same explicit contract.
    """
    values = np.asarray(timestamps, dtype=np.float32)
    buffer = dataset.writer.episode_buffer
    if (values.shape != (buffer["size"],) or not len(values)
            or not np.isfinite(values).all() or np.any(np.diff(values) <= 0)):
        raise ValueError("Episode timestamps must be finite, increasing, and match its frame count")
    buffer["timestamp"] = values.tolist()
    dataset.save_episode(parallel_encoding=False)
