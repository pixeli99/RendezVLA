"""Train the feedback gain around DynamicVLA plans and compare both on held-out episodes.

    python scripts/train_feedback.py --cache CACHE --forecaster FOLD --out RUN

FOLD is a run of train_forecaster.py with --fold. The gain trains on the episodes that this
forecaster never saw, and must be deployed with this same forecaster: it adapts to its
habits. The last tenth of these episodes chooses between variants; the test split is only read with --test.
With --clean the network trains on true object states instead, so it cannot learn to read
the recorded arm from the forecasts; the test still uses the forecasts.
The error is the distance of the commanded position to the expert command. Recorded frames
do not react to the policy, so this is not a success rate.
"""

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from policies.rendezvla.feedback import FeedbackGain, feedback_inputs

FAST, EXECUTE = 2, 8


class Plans:
    """Plans with the forecasts of every later frame, on the GPU."""

    def __init__(self, cache, split, denoise, numbers, forecast):
        cols, base = [], 0
        for i in numbers:
            p = dict(np.load(cache / f"plans_{split}_{denoise}" / f"part{i:04d}.npz"))
            meta = np.load(cache / split / f"part{i:04d}.npz")
            pos, sigma = forecast(i)
            assert len(pos) == len(meta["t"])
            p.update(row=p["row"] + base, frame_ep=meta["ep"], frame_t=meta["t"], pos=pos,
                     log_sigma=sigma, truth=meta["env"][..., :3],
                     velocity=meta["env"][:, 0, -3:])
            base += len(pos)
            cols.append(p)
        for k in cols[0]:
            v = torch.from_numpy(np.concatenate([np.asarray(c[k]) for c in cols]))
            setattr(self, k, (v.float() if v.is_floating_point() else v).cuda())
        self.act = self.act[..., :3]
        ahead = torch.arange(self.pos.shape[1], device="cuda")[None, :, None] * 0.04
        self.straight = self.truth[:, :1] + self.velocity[:, None] * ahead
        self.stride = int((self.frame_t[1:] - self.frame_t[:-1]).abs().median())

    def residual(self, k, step):
        return self.expert[k, step] - self.act[k, step]

    def usable(self, k, step, seen):
        row = (self.row[k] + seen // self.stride).clamp(max=len(self.frame_t) - 1)
        same = (self.frame_ep[row] == self.ep[k]) & (self.frame_t[row] == self.t[k] + seen)
        return same & (self.t[k] + step < self.end[k]), row

    def inputs(self, k, step, seen, row, source="forecast"):
        new = {"forecast": self.pos, "clean": self.straight}[source][row]
        if source == "clean":  # as noisy as the forecaster
            new = new + 0.007 * torch.randn(len(new), 1, 3, device="cuda")
        return feedback_inputs(self.act[k], self.pos[self.row[k]], new,
                               self.log_sigma[self.row[k]], self.log_sigma[row], step, seen)


def hide(dev, context, args):
    if args.no_news:
        dev, context = torch.zeros_like(dev), context.clone()
        context[:, 12:24] = 0
    if args.no_news or args.clean:  # the uncertainty also comes from the new forecast
        context[:, 25] = 0
    return dev, context


def train(data, args, seed):
    torch.manual_seed(seed)
    net = FeedbackGain(args.dim, args.free).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for _ in range(args.steps):
        k = torch.randint(len(data.t), (args.batch,), device="cuda")
        step = torch.randint(0, 20, (args.batch,), device="cuda")
        # The newest forecast is 1 to 6 steps old, mostly 1 or 2
        u = torch.rand(args.batch, device="cuda")
        age = 1 + 2 * (u < 0.4).long() + 2 * (u < 0.1).long()
        seen = (step - age).clamp(min=0) // data.stride * data.stride
        ok, row = data.usable(k, step, seen)
        k, step, seen, row = k[ok], step[ok], seen[ok], row[ok]
        source = "clean" if args.clean else "forecast"
        dev, context = hide(*data.inputs(k, step, seen, row, source), args)
        loss = (net(dev, context) - data.residual(k, step)).norm(dim=-1).mean() * 100
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def evaluate(data, nets, args, latencies=(2, 4, 6, 8), max_shift=None):
    """Per plan: mean error in cm over the 8 executed steps, for the plan and for each net."""
    table = {}
    for latency in latencies:
        k = torch.arange(len(data.t), device="cuda")
        last = torch.full_like(k, latency + EXECUTE - 1)
        k = k[data.usable(k, last, last // data.stride * data.stride)[0]
              & (data.t[k] + latency >= data.start[k])]
        total = torch.zeros(len(k), 2 + len(nets), device="cuda")
        for s in range(latency, latency + EXECUTE):
            step = torch.full_like(k, s)
            seen = (step - FAST).clamp(min=0) // data.stride * data.stride
            ok, row = data.usable(k, step, seen)
            assert ok.all()
            r = data.residual(k, step)
            dev, context = data.inputs(k, step, seen, row)
            fixes = [torch.zeros_like(r), dev[:, 2]]
            for net in nets:
                fixes.append(net(*hide(dev, context, args)))
            limit = max_shift or args.max_shift
            fixes = [f * (limit / f.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
                     for f in fixes]
            total += torch.stack([(r - f).norm(dim=-1) for f in fixes], 1) * 100 / EXECUTE
        table[latency * 40] = (k.cpu().numpy(), total.cpu().numpy())
    return table


def summarize(data, table, names):
    ep, speed, out = data.ep.cpu().numpy(), data.speed.cpu().numpy(), {}
    early = (data.t < data.start).cpu().numpy()
    for ms, (k, err) in table.items():
        # "early": the plan was made before the expert started to move
        groups = {"all": ~early[k], "moving": ~early[k] & (speed[k] >= 0.15),
                  "still": ~early[k] & (speed[k] < 0.15), "early": early[k]}
        for group, mask in groups.items():
            e = ep[k][mask]
            per = np.stack([err[mask][e == u].mean(0) for u in np.unique(e)])
            pick = np.random.default_rng(0).integers(0, len(per), (2000, len(per)))
            boot = per[pick].mean(1)
            rec = {"episodes": len(per), "dynamicvla": round(float(per[:, 0].mean()), 3)}
            for i, name in enumerate(names, 1):
                change = np.percentile(boot[:, i] / boot[:, 0] - 1, [2.5, 97.5]) * 100
                rec[name] = {
                    "cm": round(float(per[:, i].mean()), 3),
                    "change_pct": round(100 * float(per[:, i].mean() / per[:, 0].mean() - 1), 1),
                    "ci95_pct": change.round(1).tolist(),
                    "episodes_better": round(float((per[:, i] < per[:, 0]).mean()), 2),
                }
            out.setdefault(group, {})[ms] = rec
    return out


def show(result):
    for group, table in result.items():
        for ms, rec in table.items():
            text = [f"{n} {v['cm']:.2f} ({v['change_pct']:+.0f}%, {v['ci95_pct']}, "
                    f"{v['episodes_better']:.0%} better)" for n, v in rec.items()
                    if isinstance(v, dict)]
            print(f"{group:6s} {ms:3d} ms n={rec['episodes']}: DynamicVLA "
                  f"{rec['dynamicvla']:.2f} | " + " | ".join(text), flush=True)


def main(args):
    cache, out = pathlib.Path(args.cache), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def held_out(i):
        z = np.load(pathlib.Path(args.forecaster) / f"part{i:04d}.npz")
        return z["pos"], z["log_sigma"]

    parts = sorted(int(p.stem[4:]) for p in pathlib.Path(args.forecaster).glob("part*.npz"))
    cut = len(parts) - max(1, len(parts) // 10)
    data = Plans(cache, "train", args.denoise, parts[:cut], held_out)
    nets = [train(data, args, seed) for seed in range(args.seeds)]
    torch.save([net.state_dict() for net in nets], out / "feedback.pt")
    names = ["fixed_shift", *[f"seed{i}" for i in range(args.seeds)]]
    print(f"{len(data.t)} training plans, validation:", flush=True)
    val = Plans(cache, "train", args.denoise, parts[cut:], held_out)
    result = {"args": vars(args), "val": summarize(
        val, evaluate(val, nets, args), names)}
    show(result["val"])
    for limit in (0.15, 0.3, 10.0):
        r = summarize(val, evaluate(val, nets, args, (6, 8), limit), names)
        print(f"validation, corrections up to {limit} m:", {
            f"{g} {ms} ms": r[g][ms]["seed0"]["cm"] for g in r for ms in r[g]}, flush=True)
    if args.test:
        z = np.load(pathlib.Path(args.forecaster) / "test_forecast.npz")
        sizes = [len(np.load(p)["t"]) for p in sorted((cache / "test").glob("part*.npz"))]
        ends = np.cumsum([0, *sizes])
        test = Plans(cache, "test", args.denoise, range(len(sizes)), lambda i: (
            z["pos"][ends[i] : ends[i + 1]], z["log_sigma"][ends[i] : ends[i + 1]]))
        result["test"] = summarize(test, evaluate(test, nets, args), names)
        print("test:")
        show(result["test"])
    (out / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--forecaster", required=True, help="run with --fold")
    parser.add_argument("--out", required=True)
    parser.add_argument("--denoise", type=int, default=10)
    parser.add_argument("--free", action="store_true", help="residual instead of a gain")
    parser.add_argument("--no_news", action="store_true", help="hide the refreshed track")
    parser.add_argument("--clean", action="store_true", help="train on true object states")
    parser.add_argument("--max_shift", type=float, default=0.3, help="as refresh_max_shift")
    parser.add_argument("--steps", type=int, default=24_000)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--test", action="store_true")
    main(parser.parse_args())
