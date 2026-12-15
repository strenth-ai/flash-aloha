"""Offline checks for current/fault correlation; no CAN port or GUI is opened."""

import csv
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pi_rollout.tests import joint2_tracker as module


@pytest.mark.parametrize("direction", [1, -1])
def test_current_fault_markers_csv_and_stale_data(monkeypatch, direction):
    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(module.tk, "Label", lambda *args, **kwargs: Mock())
    canvas = Mock()
    canvas.winfo_width.return_value = 1000
    canvas.winfo_height.return_value = 350
    monkeypatch.setattr(module.tk, "Canvas", lambda *args, **kwargs: canvas)
    high = SimpleNamespace(time_stamp=100.0, motor_2=SimpleNamespace(can_id=0x252, current=1250))
    low = SimpleNamespace(time_stamp=100.0, motor_2=SimpleNamespace(can_id=0x262, foc_status_code=0x40))
    sdk = SimpleNamespace(GetArmHighSpdInfoMsgs=lambda: high, GetArmLowSpdInfoMsgs=lambda: low)
    log_file = io.StringIO()
    log_file.name = "simulated.csv"
    graph = module.CurrentGraph(Mock(), sdk, log_file)
    assert graph.samples[-1][1] == 1.25
    assert not graph.events

    # A collision and driver error can appear while overcurrent remains false.
    clock[0] = high.time_stamp = low.time_stamp = 100.02
    high.motor_2.current = 2600 * direction
    low.motor_2.foc_status_code = 0x70
    graph.update()
    assert graph.peak == 2.6
    assert list(graph.events) == [(100.02, "Collision, Driver error")]
    assert f"Latest current: {2.6 * direction:.3f} A" in graph.last_event.config.call_args.kwargs["text"]
    assert "Peak |I| so far: 2.600 A" in graph.last_event.config.call_args.kwargs["text"]
    waveforms = [call for call in canvas.create_line.call_args_list if call.kwargs.get("fill") == "#1769aa"]
    assert waveforms
    assert all(25 <= y <= 305 for call in waveforms for y in call.args[1::2])
    graph.update()
    assert len(graph.events) == 1  # A latched flag is not a new trip each poll.

    # Low-speed status can update without a new high-speed current sample.
    clock[0] = low.time_stamp = 100.04
    low.motor_2.foc_status_code = 0x74
    graph.update()
    assert graph.events[-1] == (100.04, "Overcurrent")
    assert len(graph.samples) == 2

    clock[0] = high.time_stamp = low.time_stamp = 100.06
    high.motor_2.current = 0
    low.motor_2.foc_status_code = 0x40
    graph.update()
    assert graph.samples[-1][1] == 0
    assert graph.peak == 2.6
    assert graph.previous_flags == (False, False, False)

    clock[0] = 102
    graph.update()
    assert "stale" in graph.flags.config.call_args.kwargs["text"]
    rows = list(csv.DictReader(io.StringIO(log_file.getvalue())))
    assert rows[1]["current_A"] == f"{2.6 * direction:.6f}"
    assert (rows[1]["collision"], rows[1]["overcurrent"], rows[1]["driver_error"]) == ("1", "0", "1")
    assert rows[-1]["current_A"] == rows[-1]["collision"] == ""
    clock[0] = 120
    graph.update()
    assert not graph.samples and not graph.events


def test_main_preserves_passive_connection_and_closes_log(monkeypatch, tmp_path):
    import piper_sdk

    root = Mock()
    sdk = Mock()
    monkeypatch.setattr(module.tk, "Tk", lambda: root)
    constructor = Mock(return_value=sdk)
    monkeypatch.setattr(piper_sdk, "C_PiperInterface_V3", constructor)
    graph = Mock()
    monkeypatch.setattr(module, "CurrentGraph", graph)
    log_path = tmp_path / "joint2.csv"
    module.main(["--csv", str(log_path)])
    constructor.assert_called_once_with(can_name="can4")
    sdk.ConnectPort.assert_called_once_with(piper_init=False)
    sdk.DisconnectPort.assert_called_once_with(thread_timeout=1.0)
    assert [call[0] for call in sdk.method_calls] == ["ConnectPort", "DisconnectPort"]
    assert graph.call_args.args[2].closed
