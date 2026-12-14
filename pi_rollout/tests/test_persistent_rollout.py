"""Persistent lifecycle checks using fake policies, fake runs, and a pseudo terminal."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import os
import pty
from queue import Empty
import sys
import termios
import threading
from types import SimpleNamespace

import pytest
import numpy as np

from inference.policy_transport import TimingStats
from pi_rollout import local_pi05, pi05_rollout as rollout


@pytest.mark.parametrize("outcome", [None, "q", RuntimeError("camera unavailable"), KeyboardInterrupt()])
def test_persistent_retries_without_reloading(monkeypatch, outcome):
    policy = object()
    loads, runs, controls = [], [], []
    keys = iter(["r", "r", "q"])

    class Inputs:
        def get(self):
            return next(keys)

        def get_nowait(self):
            raise Empty

    inputs = Inputs()

    @contextmanager
    def fake_controls():
        controls.append(True)
        yield inputs

    def load(args):
        loads.append(args)
        return policy

    def run(args, *, policy, inputs):
        runs.append((args, policy, inputs))
        if len(runs) == 1 and isinstance(outcome, BaseException):
            raise outcome
        return outcome if isinstance(outcome, str) else None

    monkeypatch.setattr(local_pi05, "LocalPi05Runtime", load)
    monkeypatch.setattr(rollout, "rollout_controls", fake_controls)
    monkeypatch.setattr(rollout, "run_live", run)
    args = SimpleNamespace()

    rollout.run_persistent(args)

    assert loads == [args]
    assert runs == [(args, policy, inputs)] * 2
    assert controls == [True]


def test_persistent_x_exits_without_another_menu(monkeypatch):
    @contextmanager
    def controls():
        yield SimpleNamespace(get=lambda: "r")

    monkeypatch.setattr(local_pi05, "LocalPi05Runtime", lambda _: object())
    monkeypatch.setattr(rollout, "rollout_controls", controls)
    monkeypatch.setattr(rollout, "run_live", lambda *args, **kwargs: "x")
    rollout.run_persistent(SimpleNamespace())


def test_terminal_reader_stops_and_restores_terminal(monkeypatch):
    master, slave = pty.openpty()
    previous = termios.tcgetattr(slave)
    try:
        with os.fdopen(os.dup(slave)) as terminal:
            monkeypatch.setattr(sys, "stdin", terminal)
            with pytest.raises(RuntimeError, match="run error"):
                with rollout.rollout_controls() as inputs:
                    os.write(master, b"Rcq")
                    assert [inputs.get(timeout=1) for _ in range(3)] == ["r", "c", "q"]
                    raise RuntimeError("run error")
            assert termios.tcgetattr(slave) == previous
            assert not any(t.name == "pi05-rollout-controls" for t in threading.enumerate())
    finally:
        os.close(master)
        os.close(slave)


def test_session_close_drains_inference_and_discards_old_result():
    entered, release = threading.Event(), threading.Event()

    def query(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        actions = np.zeros((1, 50, 7))
        return actions, {}, actions.shape

    runtime = SimpleNamespace(
        args=SimpleNamespace(async_inference=True, query_frequency=25, async_prefetch_steps=25,
                             fps=60, persistent=True),
        client=None, query=query, horizon=50, timing=TimingStats(enabled=False, interval=10),
    )
    session = rollout.SmoothedPolicySession(runtime)
    session.worker.submit(image_dict={}, qpos=np.zeros(7), prompt="test", query_index=0, submit_chunk_step=0)
    try:
        assert entered.wait(1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            closed = pool.submit(session.close)
            try:
                with pytest.raises(TimeoutError):
                    closed.result(timeout=0.05)
            finally:
                release.set()
            closed.result(timeout=1)
        assert session.worker.poll_result() is None
        assert not session.worker._thread.is_alive()
    finally:
        release.set()
        session.close()


@pytest.mark.parametrize("extra", [[], ["--local-checkpoint", "/unused", "--dry-run"]])
def test_persistent_requires_local_live_mode(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["pi05_rollout.py", "--persistent", *extra])
    with pytest.raises(SystemExit) as error:
        rollout.main()
    assert error.value.code == 2


def test_main_dispatches_persistent_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pi05_rollout.py", "--persistent", "--local-checkpoint", "/unused"])
    calls = []
    monkeypatch.setattr(rollout, "run_persistent", calls.append)
    assert rollout.main() == 0
    assert len(calls) == 1 and calls[0].local_checkpoint == "/unused"
