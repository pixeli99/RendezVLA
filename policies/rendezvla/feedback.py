"""How should the hand follow an object that leaves its predicted path?

A slow policy gives the plan, a small network gives the feedback gain around it:

    executed = planned + K(context) @ (new object track - track the plan was made with)

As in linear feedback control, the correction is exactly zero without news about the object.
"""

import torch
from torch import nn

CONTEXT = 28


def feedback_inputs(plan, old, new, old_sigma, new_sigma, step, seen, lead=6):
    """Everything the gain may look at. Uses no state of the arm after the plan was made.

    plan [B, T, 3] and old [B, H, 3]: chunk and object track of the plan, same frame, index 0
    is the planning frame. new [B, H, 3]: track that starts at step `seen`. step, seen [B].
    Returns deviations [B, 4, 3] in metres and the context [B, CONTEXT].
    """
    b, last = torch.arange(len(plan), device=plan.device), old.shape[1] - 1
    goal = (step + lead).clamp(max=last)
    moments = torch.stack([seen, step, goal, (goal + lead).clamp(max=last)], 1)
    old_at = old[b[:, None], moments]
    dev = new[b[:, None], moments - seen[:, None]] - old_at
    obj = old_at[:, 2]
    ends = torch.stack([plan[:, 0], plan[b, step], plan[:, -1]], 1) - obj[:, None]
    context = torch.cat([
        10 * ends.flatten(1),
        10 * (old_at[:, 3] - old_at[:, 0]),  # expected object motion
        20 * dev.flatten(1),
        old_sigma[b, goal, None] + 4,
        new_sigma[b, goal - seen, None] + 4,
        step[:, None] / 10,
        (step - seen)[:, None] / 5,
    ], 1)
    return dev, context


class FeedbackGain(nn.Module):
    def __init__(self, dim=256, free=False):
        super().__init__()
        self.free = free  # ablation: an unconstrained residual
        self.net = nn.Sequential(
            nn.Linear(CONTEXT, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU(),
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 3 if free else 36),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, dev, context):
        out = self.net(context)
        if self.free:
            return 0.05 * out
        return torch.einsum("bij,bj->bi", out.view(-1, 3, 12), dev.flatten(1))
