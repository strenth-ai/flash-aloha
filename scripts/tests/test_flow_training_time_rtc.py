from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch


SRC_ACT_DIR = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC_ACT_DIR))

from policy.policy import LeRobotFlowPolicy  # noqa: E402


class DummyDiffusion:
    def __init__(self, prediction):
        self.prediction = prediction
        self.last_x_t = None

    def _prepare_global_conditioning(self, batch):
        return None

    def unet(self, x_t, t_embed, global_cond=None):
        self.last_x_t = x_t.detach().clone()
        return self.prediction.to(device=x_t.device, dtype=x_t.dtype)


def make_policy(
    *,
    prediction,
    training=True,
    enabled=True,
    min_delay=0,
    max_delay=2,
    distribution="uniform",
    exp_decay=1.0,
):
    policy = LeRobotFlowPolicy.__new__(LeRobotFlowPolicy)
    torch.nn.Module.__init__(policy)
    policy.training_time_rtc = enabled
    policy.training_time_rtc_min_delay = min_delay
    policy.training_time_rtc_max_delay = max_delay
    policy.training_time_rtc_delay_distribution = distribution
    policy.training_time_rtc_exp_decay = exp_decay
    policy._strict_flow_diffusion_module = DummyDiffusion(prediction)
    policy.train(training)
    return policy


class FlowTrainingTimeRTCTest(unittest.TestCase):
    def test_uniform_delay_sampling_uses_inclusive_bounds(self):
        policy = make_policy(prediction=torch.zeros((3, 2, 1)), min_delay=2, max_delay=4)

        with mock.patch("policy.policy.torch.randint", return_value=torch.tensor([2, 3, 4])) as randint:
            delays = policy._sample_training_time_rtc_delays(3, torch.device("cpu"))

        self.assertEqual(delays.tolist(), [2, 3, 4])
        self.assertEqual(randint.call_args.args[0], 2)
        self.assertEqual(randint.call_args.args[1], 5)


if __name__ == "__main__":
    unittest.main()
