"""Exercise SDK receive/reconnect ownership with a fake bus; never open CAN."""
import threading
import time
from unittest.mock import Mock

import can
import pytest

from vendor.piper_arm_sdk.robot import C_PiperInterface_V3
from piper_sdk.hardware_port.can_encapsulation import C_STD_CAN


def test_disconnect_finishes_receivers_before_cached_interface_reconnects():
    sdk = C_PiperInterface_V3(can_name='test-reconnect', can_auto_init=False, judge_flag=False)

    class Bus:
        def Init(self):
            self.closed = threading.Event()

        def ReadCanMessage(self):
            if self.closed.wait(.005):
                # Model a recv() finishing after socket shutdown.
                time.sleep(.02)
                raise can.CanOperationError('closed fake bus')
            sdk.ParseCANFrame(can.Message(arbitration_id=0x2A8,
                                          data=bytes.fromhex('0000753000004000'),
                                          is_extended_id=False, timestamp=time.time()))

        def Close(self):
            self.closed.set()

    sdk._arm_can = Bus()
    sdk._CanMonitor = lambda: time.sleep(.001)
    sdk._fps_counter.start = Mock()

    def fresh_after(stamp):
        deadline = time.monotonic() + 1
        while sdk.GetArmGripperMsgs().time_stamp <= stamp:
            assert time.monotonic() < deadline, 'Gripper receive thread stopped updating'
            time.sleep(.001)
        return sdk.GetArmGripperMsgs().time_stamp

    try:
        previous = 0.
        for _ in range(3):
            sdk.ConnectPort(piper_init=False)
            previous = fresh_after(previous)
            reader, monitor = sdk._can_deal_th, sdk._can_monitor_th
            sdk.DisconnectPort()
            assert not reader.is_alive() and not monitor.is_alive()
            assert sdk._read_can_stop_event.is_set() and sdk._can_monitor_stop_event.is_set()
            previous = sdk.GetArmGripperMsgs().time_stamp
    finally:
        sdk.DisconnectPort()
        C_PiperInterface_V3._instances.pop((C_PiperInterface_V3, 'test-reconnect'), None)


def test_reconnect_refuses_to_reuse_a_worker_that_has_not_exited():
    sdk = C_PiperInterface_V3(can_name='test-stopping', can_auto_init=False, judge_flag=False)
    sdk._arm_can = Mock()
    sdk._can_deal_th = Mock(is_alive=lambda: True)
    try:
        with pytest.raises(RuntimeError, match='Previous CAN workers'):
            sdk.ConnectPort(piper_init=False)
        assert not sdk._connected
        assert sdk._can_monitor_th is None
    finally:
        C_PiperInterface_V3._instances.pop((C_PiperInterface_V3, 'test-stopping'), None)


def test_bus_receive_has_a_bounded_wait_for_shutdown():
    port = C_STD_CAN.__new__(C_STD_CAN)
    port.bus = Mock()
    port.bus.recv.return_value = None
    port.is_can_bus_ok = lambda: True
    port.ReadCanMessage()
    port.bus.recv.assert_called_once_with(timeout=.05)
