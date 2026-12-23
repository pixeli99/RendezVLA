"""Refresh what expires: correct a running action chunk by how far the object moved
away from where the chunk assumed it would be.

    executed = planned + K @ (new forecast - forecast the plan was made with)

K is the learned feedback gain, or a scalar that shrinks with uncertainty ("shift").
Both forecasts are read at the same future moment, so a constant bias of the forecaster
cancels, and nothing changes while the object behaves as expected.
"""

import dataclasses

import torch

from policies.rendezvla.feedback import feedback_inputs


@dataclasses.dataclass
class Track:
    episode: int
    index: int  # control step of the observation
    pos: torch.Tensor  # [B, H, 3], metres in the robot frame
    log_sigma: torch.Tensor  # [B, H]
    actions: torch.Tensor | None = None  # [B, T, 3], planned positions; plans only

    def at(self, step: int):
        """Position and variance at a control step, or None outside the forecast."""
        i = step - self.index
        if not 0 <= i < self.pos.shape[1]:
            return None
        return self.pos[:, i], torch.exp(2 * self.log_sigma[:, i])


class TrackCorrector:
    def __init__(
        self, lead: int, sigma: float, max_shift: float, smooth: float, gain=None
    ):
        self.gain = gain  # a FeedbackGain replaces the shift rule and its smoothing
        self.lead = lead  # steps from command to effect
        self.var = sigma**2  # forecast variance at which the correction is halved
        self.max_shift = max_shift
        self.smooth = smooth  # weight of the newest correction
        self.reset()

    def reset(self):
        self.latest: Track | None = None
        self._plan_key = None
        self._shift = None

    def update(self, track: Track):
        if self.latest is None or track.index >= self.latest.index:
            self.latest = track

    def _target(self, plan: Track, step: int):
        now = self.latest
        if now is None or now.episode != plan.episode or now.index <= plan.index:
            return None
        if self.gain is not None:
            return self._bounded(self._feedback(plan, now, step))
        # Near the end of the plan's forecast, compare at its last step instead
        moment = min(step + self.lead, plan.index + plan.pos.shape[1] - 1)
        new, old = now.at(moment), plan.at(moment)
        if new is None or old is None:
            return None
        shift = new[0] - old[0]
        return self._bounded(shift * (self.var / (self.var + new[1] + old[1]))[:, None])

    @torch.no_grad()
    def _feedback(self, plan: Track, now: Track, step: int):
        n = torch.ones(len(plan.pos), dtype=torch.long, device=plan.pos.device)
        inputs = feedback_inputs(
            plan.actions, plan.pos, now.pos, plan.log_sigma, now.log_sigma,
            n * (step - plan.index), n * (now.index - plan.index), self.lead,
        )
        return self.gain(*inputs)

    def _bounded(self, shift):
        norm = shift.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        return shift * (self.max_shift / norm).clamp(max=1.0)

    def __call__(self, action: torch.Tensor, step: int, plan: Track | None):
        """action [B, A]: absolute position in :3, gripper command last (< 0 closes)."""
        if plan is None:
            return action
        key = (plan.episode, plan.index)
        if key != self._plan_key:  # a new plan already knows about the past shift
            self._plan_key, self._shift = key, torch.zeros_like(action[:, :3])
        target = self._target(plan, step)
        if target is not None:
            smooth = 1.0 if self.gain is not None else self.smooth
            following = action[:, -1:] >= 0  # never chase a held object, keep the last shift
            moved = self._shift + smooth * (target - self._shift)
            self._shift = torch.where(following, moved, self._shift)
        out = action.clone()
        out[:, :3] += self._shift
        return out
