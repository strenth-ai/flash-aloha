"""Recovery checks with the pip SDK parser/encoder and synthetic CAN only.

Run: python -m unittest discover -s scripts/tests -p test_piper_recover_joint.py
"""
import itertools
import time
import unittest

import can
from piper_sdk import C_PiperInterface_V3, C_STD_CAN

from scripts.piper_recover_joint import REQUIRED_IDS, recover_joint


class SyntheticPort:
    CAN_STATUS = C_STD_CAN.CAN_STATUS

    def __init__(self):
        self.recv_bus = self
        self.ids = itertools.cycle(REQUIRED_IDS)
        self.codes = [0x40, 0x70, 0x40, 0x40, 0x40, 0x40]
        self.joints = (1000, 85000, -80000, 2000, 3000, 4000)
        self.sent = []
        self.missing = None
        self.foreign_command = False
        self.mode = 1
        self.clear_works = True
        self.drop_j2_after_clear = False
        self.refault = False
        self.cleared_j2_frames = 0
        self.fail_send = False

    def recv(self, timeout):
        time.sleep(min(0.0005, timeout))
        if self.foreign_command:
            return can.Message(arbitration_id=0x155, data=bytes(8),
                               is_extended_id=False, timestamp=time.time())
        can_id = next(self.ids)
        if can_id == self.missing:
            return None
        if can_id == 0x262 and self.sent and self.sent[-1][0] == 0x475:
            if self.drop_j2_after_clear:
                return None
            self.cleared_j2_frames += 1
            if self.refault and self.cleared_j2_frames > 2:
                self.codes[1] = 0x70
        if can_id == 0x2A1:
            data = bytes((1, 0, self.mode, 2, 1, 0, 0, 0))
        elif 0x2A5 <= can_id <= 0x2A7:
            start = (can_id - 0x2A5) * 2
            data = b"".join(q.to_bytes(4, "big", signed=True)
                            for q in self.joints[start:start + 2])
        else:
            data = bytes((0, 230, 0, 39, 38, self.codes[can_id - 0x261], 0, 0))
        return can.Message(arbitration_id=can_id, data=data,
                           is_extended_id=False, timestamp=time.time())

    def SendCanMessage(self, can_id, data):
        self.sent.append((can_id, bytes(data)))
        if self.fail_send:
            return self.CAN_STATUS.SEND_MESSAGE_FAILED
        if can_id == 0x475 and self.clear_works:
            self.codes[1] = 0x40
        return self.CAN_STATUS.SEND_MESSAGE_SUCCESS


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        # can_auto_init=False ensures this real SDK never opens any CAN device.
        self.name = f"recovery-test-{id(self)}"
        self.sdk = C_PiperInterface_V3(can_name=self.name, can_auto_init=False,
                                       judge_flag=False)
        self.port = SyntheticPort()
        self.sdk._arm_can = self.port
        self.output = []

    def tearDown(self):
        C_PiperInterface_V3._instances.pop((C_PiperInterface_V3, self.name), None)

    def recover(self):
        recover_joint(self.sdk, timeout=0.12, observe=0.02, emit=self.output.append)

    def test_success_sends_measured_pose_and_exactly_one_j2_error_clear(self):
        self.recover()
        self.assertEqual([can_id for can_id, _ in self.port.sent],
                         [0x155, 0x156, 0x157, 0x475])
        commanded = tuple(int.from_bytes(data[offset:offset + 4], "big", signed=True)
                          for _, data in self.port.sent[:3] for offset in (0, 4))
        self.assertEqual(commanded, self.port.joints)
        self.assertEqual(self.port.sent[-1][1], bytes.fromhex("0200007fffae0000"))
        self.assertTrue(any("stayed at 0x40" in line for line in self.output))

    def test_persistent_fault_times_out_without_retry_or_reset(self):
        self.port.clear_works = False
        with self.assertRaises(TimeoutError):
            self.recover()
        self.assertEqual(sum(can_id == 0x475 for can_id, _ in self.port.sent), 1)
        self.assertFalse(any("stayed at 0x40" in line for line in self.output))

    def test_missing_j2_blocks_all_commands(self):
        self.port.missing = 0x262
        with self.assertRaisesRegex(TimeoutError, "0x262"):
            self.recover()
        self.assertEqual(self.port.sent, [])

    def test_missing_joint_pair_blocks_all_commands(self):
        self.port.missing = 0x2A6
        with self.assertRaisesRegex(TimeoutError, "0x2a6"):
            self.recover()
        self.assertEqual(self.port.sent, [])

    def test_j2_stops_reporting_after_clear_cannot_report_success(self):
        self.port.drop_j2_after_clear = True
        with self.assertRaisesRegex(TimeoutError, "0x262"):
            self.recover()
        self.assertFalse(any("stayed at 0x40" in line for line in self.output))

    def test_fault_returning_after_clear_stops_without_retry(self):
        self.port.refault = True
        with self.assertRaisesRegex(RuntimeError, "fault returned"):
            self.recover()
        self.assertEqual(sum(can_id == 0x475 for can_id, _ in self.port.sent), 1)

    def test_other_driver_fault_blocks_all_commands(self):
        self.port.codes[3] = 0x70
        with self.assertRaisesRegex(RuntimeError, "Another driver"):
            self.recover()
        self.assertEqual(self.port.sent, [])

    def test_failed_hold_send_prevents_error_clear(self):
        self.port.fail_send = True
        with self.assertRaisesRegex(RuntimeError, "CAN send failed"):
            self.recover()
        self.assertEqual([can_id for can_id, _ in self.port.sent], [0x155])

    def test_unexpected_mode_blocks_all_commands(self):
        self.port.mode = 0
        with self.assertRaisesRegex(RuntimeError, "Requires CAN_CTRL"):
            self.recover()
        self.assertEqual(self.port.sent, [])

    def test_active_command_publisher_blocks_all_commands(self):
        self.port.foreign_command = True
        with self.assertRaisesRegex(RuntimeError, "publisher is active"):
            self.recover()
        self.assertEqual(self.port.sent, [])

    def test_already_clear_does_not_send_anything(self):
        self.port.codes[1] = 0x40
        self.recover()
        self.assertEqual(self.port.sent, [])


if __name__ == "__main__":
    unittest.main()
