"""Check standard scheduling with synthetic actions, without model or hardware."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pi_rollout import pi05_rollout, standard_rollout


def configure(monkeypatch, tmp_path, *extra):
    (tmp_path / "config.json").write_text(json.dumps({
        "type": "pi05", "chunk_size": 50, "n_action_steps": 50,
    }))
    monkeypatch.setattr(sys, "argv", [
        "standard_rollout.py", "--local-checkpoint", str(tmp_path),
        "--checkpoint-fps", "60", *extra,
    ])
    captured = []
    monkeypatch.setattr(
        pi05_rollout, "execute_rollout", lambda args, **kwargs: captured.append((args, kwargs)) or 0,
    )
    return captured


def test_standard_executes_every_action_then_replans(monkeypatch, tmp_path):
    captured = configure(monkeypatch, tmp_path, "--dry-run")
    assert standard_rollout.main() == 0
    (args, options), = captured
    assert options == {"dry_run": True}
    assert args.query_frequency == args.first_chunk_size == 50
    assert not args.async_inference and args.async_prefetch_steps == 0
    assert args.inference_timeout_ms is None
    assert args.blending_method == "none" and args.mixing_steps == 0
    assert not args.rtc and not args.pi_temporal_agg and not args.action_interp

    observations, queries = [], []

    def observe():
        observations.append(True)
        return SimpleNamespace(images={}, qpos=np.zeros(7))

    def query(*_args, query_index, rtc_metadata):
        queries.append(query_index)
        assert rtc_metadata == {}
        actions = np.broadcast_to(
            (query_index * 100 + np.arange(50))[None, :, None], (1, 50, 7),
        ).copy()
        return actions, {}, actions.shape

    runtime = SimpleNamespace(
        args=args, client=None, query=query, horizon=50, action_dim=7,
        policy_inputs=lambda observation, images: images, rtc_metadata=lambda prefix: {},
    )
    session = pi05_rollout.SmoothedPolicySession(
        runtime, blending_method=args.blending_method, mixing_steps=args.mixing_steps,
    )
    try:
        assert session.worker is None
        actual = []
        for _ in range(101):
            action = session.tick(observe, "pick up the blue box")
            actual.append(float(action[0, 0]))
            session.committed(action)
        assert actual == [*range(50), *range(100, 150), 200]
        assert len(observations) == 3 and queries == [0, 1, 2]
        session.reset()
        assert session.tick(observe, "pick up the blue box")[0, 0] == 0
        assert queries == [0, 1, 2, 0]
    finally:
        session.close()


@pytest.mark.parametrize("extra", [["--rtc"], ["--blending-method", "sigmoid"], ["--action-interp"]])
def test_rejects_nonstandard_execution(monkeypatch, tmp_path, extra):
    captured = configure(monkeypatch, tmp_path, *extra)
    with pytest.raises(SystemExit) as error:
        standard_rollout.main()
    assert error.value.code == 2
    assert captured == []
