import dataclasses

import torch

from policies.rendezvla.feedback import FeedbackGain
from policies.rendezvla.refresh import Track, TrackCorrector

H = 28


def track(index, velocity=0.0, offset=0.0, episode=0, log_sigma=-6.0):
    """An object on the x axis: x = velocity * step + offset."""
    pos = torch.zeros(1, H, 3)
    pos[0, :, 0] = velocity * (index + torch.arange(H)) + offset
    return Track(episode, index, pos, torch.full((1, H), log_sigma))


def action(gripper=1.0):
    return torch.tensor([[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, gripper]])


def corrector(**kw):
    return TrackCorrector(**{"lead": 6, "sigma": 0.05, "max_shift": 0.15, "smooth": 1.0, **kw})


def shift(c, a, step, plan):
    return (c(a, step, plan) - a)[0, :3]


def test_no_change_when_the_object_moves_as_expected():
    c = corrector()
    c.update(track(4, velocity=0.01))
    assert shift(c, action(), 8, track(0, velocity=0.01)).abs().max() < 1e-6


def test_constant_forecaster_bias_cancels():
    c = corrector()
    c.update(track(4, offset=0.07))
    assert shift(c, action(), 8, track(0, offset=0.07)).abs().max() < 1e-6


def test_follows_a_displaced_object():
    c = corrector()
    c.update(track(4, offset=0.05))
    torch.testing.assert_close(
        shift(c, action(), 8, track(0)), torch.tensor([0.05, 0, 0]), atol=1e-3, rtol=0
    )


def test_never_chases_a_held_object():
    c = corrector()
    c.update(track(4, offset=0.05))
    assert torch.equal(c(action(-1.0), 8, track(0)), action(-1.0))


def test_shift_is_bounded_and_shrinks_with_uncertainty():
    c = corrector()
    c.update(track(4, offset=3.0))
    assert abs(shift(c, action(), 8, track(0)).norm() - 0.15) < 1e-4
    c = corrector()
    c.update(track(4, offset=0.05, log_sigma=0.0))
    assert shift(c, action(), 8, track(0)).norm() < 1e-3


def test_ignores_other_episodes_and_older_observations():
    c = corrector()
    c.update(track(4, offset=0.05, episode=1))
    assert shift(c, action(), 8, track(0)).abs().max() == 0
    c = corrector()
    c.update(track(2, offset=0.05))
    assert shift(c, action(), 8, track(3)).abs().max() == 0


def test_starts_over_with_a_new_plan():
    c = corrector(smooth=0.5)
    c.update(track(4, offset=0.05))
    c(action(), 8, track(0))
    c.update(track(9, offset=0.05))
    assert shift(c, action(), 10, track(6, offset=0.05)).abs().max() < 1e-6


def test_without_a_plan_the_action_is_untouched():
    assert torch.equal(corrector()(action(), 0, None), action())


def test_keeps_the_last_shift_when_the_gripper_closes():
    c = corrector()
    c.update(track(4, offset=0.05))
    before = shift(c, action(), 8, track(0))
    c.update(track(7, offset=0.12))
    torch.testing.assert_close(shift(c, action(-1.0), 9, track(0)), before)


def plan(index, **kw):
    return dataclasses.replace(track(index, **kw), actions=torch.zeros(1, 20, 3))


def test_learned_gain_replaces_the_shift():
    gain = FeedbackGain()
    c = corrector(gain=gain)
    c.update(track(4, offset=0.05))
    assert shift(c, action(), 8, plan(0)).abs().max() == 0  # untrained
    # A constant gain that follows half of the deviation at the moment of effect
    with torch.no_grad():
        gain.net[-1].bias.view(3, 12)[:, 6:9] = 0.5 * torch.eye(3)
    torch.testing.assert_close(
        shift(c, action(), 8, plan(0)), torch.tensor([0.025, 0, 0]), atol=1e-6, rtol=0
    )
    c.update(track(6, velocity=0.0))  # back on the expected path
    assert shift(c, action(), 9, plan(0)).abs().max() < 1e-7
