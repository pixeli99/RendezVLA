import torch

from policies.rendezvla.forecaster import (
    Forecast,
    KinematicResidualForecaster,
    RendezvousConditioner,
    before_grasp,
    forecast_loss,
    same_object,
)

H, DT = 20, 0.04


def make(residual=True):
    torch.manual_seed(0)
    return KinematicResidualForecaster(32, 64, 4, 2, 4, H, DT, residual)


def test_starts_as_constant_velocity():
    fc = make()(torch.randn(3, 11, 32), torch.ones(3, 11, dtype=torch.bool))
    t = torch.arange(H)[None, :, None] * DT
    torch.testing.assert_close(fc.pos, fc.pos[:, :1] + fc.vel[:, None] * t)


def test_padding_tokens_are_ignored():
    net = make().eval()
    x, valid = torch.randn(2, 11, 32), torch.ones(2, 11, dtype=torch.bool)
    valid[:, 7:9] = False
    y = x.clone()
    y[:, 7:9] = 1e3
    torch.testing.assert_close(net(x, valid).pos, net(y, valid).pos)


def test_conditioner_is_silent_at_init():
    fc = Forecast(torch.randn(2, H, 3), torch.randn(2, 3), torch.randn(2, H))
    assert RendezvousConditioner(64, 48, H)(fc).abs().max() == 0


def test_padded_steps_do_not_count():
    fc = Forecast(torch.zeros(1, H, 3), torch.zeros(1, 3), torch.zeros(1, H))
    pos, valid = torch.zeros(1, H, 3), torch.ones(1, H, dtype=torch.bool)
    pos[:, 15:], valid[:, 15:] = 5.0, False
    loss, info = forecast_loss(fc, pos, torch.zeros(1, 3), valid)
    assert loss == 0 and info["Forecast/ErrorCm"] == 0


def test_residual_learns_deceleration_that_constant_velocity_cannot():
    """Objects that brake: the residual head must beat the ablation without it."""
    t = torch.arange(H)[None, :, None] * DT
    err = {}
    proj, bias = torch.randn(6, 32) * 2, torch.randn(32)  # LayerNorm hides raw scale
    for residual in (True, False):
        net = make(residual)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(500):
            p0, v0 = torch.randn(64, 3) * 0.2, torch.randn(64, 3) * 0.4
            pos = p0[:, None] + v0[:, None] * (1 - torch.exp(-3 * t)) / 3
            tokens = torch.tanh(torch.cat([p0, v0], -1) @ proj + bias)[:, None]
            fc = net(tokens, torch.ones(64, 1, dtype=torch.bool))
            loss, info = forecast_loss(fc, pos, v0, torch.ones(64, H, dtype=torch.bool))
            opt.zero_grad()
            loss.backward()
            opt.step()
        err[residual] = info["Forecast/ErrorCm"]
    assert err[True] < 0.7 * err[False], err


def test_labels_stop_when_the_target_object_changes():
    pos = torch.zeros(1, 6, 3)
    pos[:, 3:] = 0.4
    assert same_object(pos, 0.06)[0].tolist() == [True] * 3 + [False] * 3


def test_labels_stop_at_the_grasp():
    gripper = torch.tensor([[1.0, 1.0, -1.0, 1.0], [1.0] * 4])
    assert before_grasp(gripper, 6).tolist() == [[True] * 2 + [False] * 4, [True] * 6]


def test_amount_of_padding_does_not_matter():
    net = make().eval()
    x = torch.randn(1, 9, 32)
    short = net(x, torch.ones(1, 9, dtype=torch.bool)).pos
    padded = torch.cat([x[:, :6], torch.randn(1, 5, 32), x[:, 6:]], dim=1)
    valid = torch.ones(1, 14, dtype=torch.bool)
    valid[:, 6:11] = False
    torch.testing.assert_close(net(padded, valid).pos, short)
