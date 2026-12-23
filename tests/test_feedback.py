import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from policies.rendezvla.feedback import FeedbackGain, feedback_inputs


def example(n=6):
    torch.manual_seed(0)
    plan, old = torch.randn(n, 20, 3), torch.randn(n, 28, 3).cumsum(1) * 0.01
    sigma = torch.full((n, 28), -4.0)
    step, seen = torch.tensor([2, 5, 9, 12, 16, 19]), torch.tensor([0, 3, 6, 10, 14, 16])
    return plan, old, sigma, step, seen


def shifted(old, seen):
    """The old track as seen from step `seen`, padded at its end."""
    idx = (seen[:, None] + torch.arange(28)).clamp(max=27)
    return old[torch.arange(len(old))[:, None], idx]


def test_no_news_means_no_correction():
    plan, old, sigma, step, seen = example()
    net = FeedbackGain()
    torch.nn.init.normal_(net.net[-1].weight)
    dev, context = feedback_inputs(plan, old, shifted(old, seen), sigma, sigma, step, seen)
    assert dev.abs().max() < 1e-6
    assert net(dev, context).abs().max() < 1e-5


def test_deviation_is_read_at_the_same_moment():
    plan, old, sigma, step, seen = example()
    move = torch.tensor([0.03, -0.02, 0.01])
    dev, _ = feedback_inputs(plan, old, shifted(old, seen) + move, sigma, sigma, step, seen)
    torch.testing.assert_close(dev, move.expand_as(dev), atol=1e-6, rtol=0)


def test_inputs_do_not_depend_on_the_origin():
    plan, old, sigma, step, seen = example()
    new, off = shifted(old, seen) + 0.02, torch.tensor([1.0, 2.0, 3.0])
    a = feedback_inputs(plan, old, new, sigma, sigma, step, seen)
    b = feedback_inputs(plan + off, old + off, new + off, sigma, sigma, step, seen)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=1e-4, rtol=0)


def test_untrained_network_keeps_the_plan():
    plan, old, sigma, step, seen = example()
    inputs = feedback_inputs(plan, old, shifted(old, seen) + 0.05, sigma, sigma, step, seen)
    for free in (False, True):
        assert FeedbackGain(free=free)(*inputs).abs().max() == 0
