"""Object forecasting and per-step conditioning of the action tokens.

Positions are metres in the robot frame, relative to the end effector at the
observation time. The delta actions share this origin, so step i of the action
chunk and step i of the forecast describe the same moment in the same frame.
"""

import dataclasses
import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

LOG_SIGMA_RANGE = (-6.0, 1.0)  # 2.5 mm .. 2.7 m
POS_SCALE = 0.25
VEL_SCALE = 0.5


@dataclasses.dataclass
class Forecast:
    pos: torch.Tensor  # [B, H, 3], pos[:, i] is i control steps after the observation
    vel: torch.Tensor  # [B, 3], velocity at the observation
    log_sigma: torch.Tensor  # [B, H], isotropic

    def detach(self) -> "Forecast":
        return Forecast(self.pos.detach(), self.vel.detach(), self.log_sigma.detach())


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_s = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_m = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(self, q, memory, ignore):
        q = q + self.cross(
            self.norm_q(q), memory, memory, key_padding_mask=ignore, need_weights=False
        )[0]
        s = self.norm_s(q)
        q = q + self.self_attn(s, s, s, need_weights=False)[0]
        return q + self.mlp(self.norm_m(q))


class KinematicResidualForecaster(nn.Module):
    """p(t) = p0 + v0 * t + s(t)^2 * r(t), read from the VLM input tokens.

    The s^2 factor makes the residual and its slope vanish at t = 0, so p0 and v0 keep
    their physical meaning and r only explains friction, turns and contacts.
    """

    def __init__(self, in_dim, dim, heads, layers, queries, horizon, dt, residual=True):
        super().__init__()
        self.horizon, self.residual = horizon, residual
        self.norm_in = nn.LayerNorm(in_dim)
        self.proj_in = nn.Linear(in_dim, dim)
        self.queries = nn.Parameter(torch.randn(queries, dim) * 0.02)
        self.blocks = nn.ModuleList([_Block(dim, heads) for _ in range(layers)])
        self.norm_out = nn.LayerNorm(dim)
        self.head_kin = nn.Linear(queries * dim, 6)
        self.head_sigma = nn.Linear(queries * dim, horizon)
        if residual:
            self.head_res = nn.Linear(queries * dim, horizon * 3)
            nn.init.zeros_(self.head_res.weight)
            nn.init.zeros_(self.head_res.bias)
        nn.init.zeros_(self.head_sigma.weight)
        nn.init.constant_(self.head_sigma.bias, math.log(0.1))
        # Rebuilt from the config, so not part of the checkpoint
        self.register_buffer("t", torch.arange(horizon).float() * dt, persistent=False)

    @staticmethod
    def _position(valid, dim):
        # Counts valid tokens only: the padding of the instruction must not move the state
        pos = (valid.cumsum(dim=1) - 1).float()[..., None]
        freq = torch.exp(
            torch.arange(0, dim, 2, device=valid.device).float()
            * (-math.log(1e4) / dim)
        )
        return torch.cat([torch.sin(pos * freq), torch.cos(pos * freq)], dim=-1)

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> Forecast:
        memory = self.proj_in(self.norm_in(tokens.to(self.proj_in.weight.dtype)))
        memory = memory + self._position(valid, memory.shape[2]).to(memory.dtype)
        q = self.queries.expand(len(memory), -1, -1)
        for block in self.blocks:
            q = block(q, memory, ~valid)
        h = self.norm_out(q).flatten(1)

        p0, vel = self.head_kin(h).split(3, dim=-1)
        p0, vel = p0 * POS_SCALE, vel * VEL_SCALE
        t = self.t[None, :, None]
        pos = p0[:, None] + vel[:, None] * t
        if self.residual:
            s = t / self.t[-1]
            pos = pos + s**2 * self.head_res(h).view(-1, self.horizon, 3) * POS_SCALE
        return Forecast(pos, vel, self.head_sigma(h).clamp(*LOG_SIGMA_RANGE))


class RendezvousConditioner(nn.Module):
    """Tells action token i where the object will be when action i is executed.

    The last layer starts at zero: before training, the policy equals its base model.
    """

    def __init__(self, dim: int, out_dim: int, horizon: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.out = nn.Linear(dim, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.horizon = horizon
        self.register_buffer("s", torch.linspace(0, 1, horizon), persistent=False)

    def forward(self, fc: Forecast) -> torch.Tensor:
        b, h = len(fc.pos), self.horizon  # the forecast reaches beyond the chunk
        feats = torch.cat(
            [
                fc.pos[:, :h] / POS_SCALE,
                (fc.vel / VEL_SCALE)[:, None].expand(b, h, 3),
                fc.log_sigma[:, :h, None],
                self.s[None, :, None].expand(b, h, 1),
            ],
            dim=-1,
        )
        return self.out(F.silu(self.net(feats)))


def same_object(pos: torch.Tensor, max_step: float) -> torch.Tensor:
    """[B, H], False from the step where the label jumps to another object.

    Multi-object episodes label the current target only, so the track can teleport.
    """
    jump = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1) > max_step
    return F.pad(jump, (1, 0)).cumsum(dim=1) == 0


def before_grasp(gripper: torch.Tensor, horizon: int) -> torch.Tensor:
    """[B, horizon], False once the gripper is told to close (command < 0).

    A held object follows the hand, so its path is no longer a property of the scene.
    """
    closed = (gripper < 0).cumsum(dim=1) > 0
    tail = closed[:, -1:].expand(-1, max(0, horizon - closed.shape[1]))
    return ~torch.cat([closed, tail], dim=1)[:, :horizon]


def forecast_loss(fc: Forecast, pos, vel, valid) -> tuple[torch.Tensor, dict]:
    """Smooth-L1 on the trajectory and velocity, plus an NLL that only trains sigma.

    pos [B, H, 3] and vel [B, 3] are labels in the frame of the forecast; valid [B, H]
    is False past the episode end.
    """
    w = valid.float()
    n = w.sum().clamp(min=1.0)
    l_pos = F.smooth_l1_loss(
        fc.pos / POS_SCALE, pos / POS_SCALE, reduction="none", beta=0.1
    ).sum(-1)
    l_vel = F.smooth_l1_loss(fc.vel / VEL_SCALE, vel / VEL_SCALE, beta=0.1)
    # Position errors are detached: uncertainty must not become a way to skip hard samples
    sq = (fc.pos.detach() - pos).square().sum(-1)
    nll = 0.5 * sq * torch.exp(-2 * fc.log_sigma) + 3 * fc.log_sigma
    loss = (l_pos * w).sum() / n + l_vel + 0.1 * (nll * w).sum() / n
    err_cm = 100 * sq.sqrt()
    return loss, {
        "Forecast/Loss": loss.item(),
        "Forecast/ErrorCm": ((err_cm * w).sum() / n).item(),
        "Forecast/ErrorCmLast": (
            (err_cm[:, -1] * w[:, -1]).sum() / w[:, -1].sum().clamp(min=1.0)
        ).item(),
    }
