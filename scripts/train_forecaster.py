"""Train the object forecaster on cached vision tokens and test it on held-out episodes.

    python scripts/train_forecaster.py --ckpt CKPT --cache CACHE --data DOM_DIR --out RUN [--episodes 2000]

Reports the aim error of a chunk that uses one forecast ("once") or refreshes it while
it runs ("refresh"), in the setting of scripts/analyze_motion.py.
"""

import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_motion import approach_phase
from cache_features import load_policy

from policies.rendezvla.forecaster import (
    KinematicResidualForecaster,
    before_grasp,
    forecast_loss,
    same_object,
)

DT, LEAD, EXECUTE, FAST = 0.04, 6, 8, 2


class Cache:
    """All parts of a split, or those with the given numbers (100 episodes each)."""

    def __init__(self, folder, parts=None):
        self.meta, self.tokens, self.where = [], [], []
        paths = sorted(pathlib.Path(folder).glob("part*.npz"))
        for path in paths if parts is None else [paths[i] for i in parts]:
            meta = dict(np.load(path))
            keep = np.arange(len(meta["t"]))
            self.meta.append(meta)
            self.tokens.append(np.load(path.with_suffix(".npy"), mmap_mode="r"))
            self.where.append(np.stack([np.full(len(keep), len(self.meta) - 1), keep], 1))
        self.where = np.concatenate(self.where)
        self.all = {k: np.concatenate([m[k] for m in self.meta]) for k in self.meta[0]}

    def __len__(self):
        return len(self.where)

    def batch(self, idx):
        out = {k: torch.from_numpy(v[idx]) for k, v in self.all.items()}
        out["tokens"] = torch.from_numpy(
            np.stack([self.tokens[p][i] for p, i in self.where[idx]])
        )
        return out


class Sampler(torch.utils.data.Dataset):
    """Random batches of frames that still have something to predict."""

    def __init__(self, cache, steps, batch, seed, max_step):
        valid = labels_valid(
            torch.from_numpy(cache.all["env"]), torch.from_numpy(cache.all["env_pad"]),
            torch.from_numpy(cache.all["gripper"]), max_step,
        )
        self.usable = np.flatnonzero(valid[:, 1].numpy())
        self.cache, self.steps, self.size, self.seed = cache, steps, batch, seed

    def __len__(self):
        return self.steps

    def __getitem__(self, step):
        rng = np.random.default_rng([self.seed, step])
        return self.cache.batch(np.sort(rng.choice(self.usable, self.size)))


def labels_valid(env, env_pad, gripper, max_step):
    return same_object(env[..., :3], max_step) & before_grasp(gripper, env.shape[1]) & ~env_pad


class Tokens:
    """Cached vision tokens -> the exact input the forecaster gets inside the policy."""

    def __init__(self, policy):
        self.policy, self.dim = policy, None

    @torch.no_grad()
    def __call__(self, b):
        model, policy = self.policy.model, self.policy
        image = b["tokens"].float()
        lang = model.vlm_with_expert.embed_language_tokens(b["lang"])
        state = policy.normalize_inputs({"observation.state": b["state"][:, None],
                                         **{k: image[:, :1, :1] for k in policy.config.image_features}})
        state = model.state_proj(policy.prepare_state(state))[:, None]
        scale = image.shape[-1] ** 0.5
        tokens = torch.cat([image * scale, lang.float() * scale, state.float()], dim=1)
        ones = b["lang_mask"].new_ones
        valid = torch.cat([ones(image.shape[:2]), b["lang_mask"], ones(len(image), 1)], dim=1)
        return tokens, valid


def to_cuda(b):
    return {k: v.cuda(non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def predict(net, tokens, cache, batch=512):
    pos, log_sigma = [], []
    for i in range(0, len(cache), batch):
        b = to_cuda(cache.batch(np.arange(i, min(len(cache), i + batch))))
        fc = net(*tokens(b))
        pos.append((fc.pos + b["state"][:, None, :3]).cpu())
        log_sigma.append(fc.log_sigma.cpu())
    return torch.cat(pos).numpy(), torch.cat(log_sigma).numpy()


def aim_errors(cache, pred, max_step, phases, min_speed=0.15):
    """cm, one row per latency; also per-episode means for the confidence interval."""
    a = cache.all
    env = a["env"]
    valid = labels_valid(*(torch.from_numpy(a[k]) for k in ("env", "env_pad", "gripper")),
                         max_step).numpy()
    truth, vel = env[:, :, :3], env[:, 0, -3:]
    row = {(e, t): i for i, (e, t) in enumerate(zip(a["ep"].tolist(), a["t"].tolist()))}
    table = {}
    for latency in (0, 2, 4, 6, 8):
        rec = []
        for (ep, t), i in row.items():
            if np.linalg.norm(vel[i]) < min_speed:
                continue
            last = latency + EXECUTE - 1 + LEAD
            start, end = phases[ep]
            if t < start or t + last >= end or not valid[i, last]:
                continue
            for step in range(latency, latency + EXECUTE):
                goal, seen = step + LEAD, max(0, step - FAST)
                j = row.get((ep, t + seen))
                if j is None:
                    break
                p, h = truth[i, goal], goal - seen
                err = lambda x: 100 * np.linalg.norm(x - p)
                rec.append((
                    ep,
                    err(truth[i, 0]),
                    err(pred[i, goal]),
                    err(pred[j, h]),
                    err(truth[i, 0] + vel[i] * goal * DT),
                    err(truth[j, 0] + vel[j] * h * DT),
                    # displacement seen by the refresh vs the one a perfect forecaster sees
                    100 * np.linalg.norm(pred[j, h] - pred[i, goal]),
                ))
        table[latency * 40] = np.array(rec)
    return table


COLUMNS = ("no_forecast", "once", "refresh", "true_state_once", "true_state_refresh", "shift")


def summarize(table):
    out = {}
    for ms, rec in table.items():
        eps = np.unique(rec[:, 0])
        per = np.stack([rec[rec[:, 0] == e, 1:].mean(0) for e in eps])
        pick = np.random.default_rng(0).integers(0, len(eps), (2000, len(eps)))
        gain = (per[:, 2] - per[:, 1])[pick].mean(1)
        out[ms] = {
            "episodes": len(eps),
            **{c: round(float(v), 2) for c, v in zip(COLUMNS, rec[:, 1:].mean(0))},
            "refresh_minus_once_ci95": [round(float(x), 2) for x in np.percentile(gain, [2.5, 97.5])],
        }
    return out


def main(args):
    torch.manual_seed(args.seed)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(args.ckpt)
    cfg, tokens = policy.config, Tokens(policy)
    net = KinematicResidualForecaster(
        policy.model.vlm_with_expert.vlm_config.text_config.hidden_size,
        cfg.forecast_dim, cfg.forecast_heads, cfg.forecast_layers, cfg.forecast_queries,
        cfg.forecast_horizon, cfg.control_dt, not args.constant_velocity,
    ).cuda()
    folder = pathlib.Path(args.cache) / "train"
    parts = range(len(list(folder.glob("part*.npz"))))
    if args.episodes:
        parts = parts[: math.ceil(args.episodes / 100)]
    if args.fold is not None:  # leave every other part out
        parts = parts[1 - args.fold :: 2]
    train = Cache(folder, parts)
    test = Cache(pathlib.Path(args.cache) / "test")
    sampler = Sampler(train, args.steps, args.batch, args.seed, cfg.label_max_step)
    print(f"{len(np.unique(train.all['ep']))} training episodes, {len(sampler.usable)} usable "
          f"frames; {len(np.unique(test.all['ep']))} test episodes", flush=True)
    loader = torch.utils.data.DataLoader(
        sampler, batch_size=None, num_workers=args.workers, pin_memory=True
    )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    warm = min(500, args.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / args.steps))))
    tick, log = time.time(), []
    for step, b in enumerate(loader):
        b = to_cuda(b)
        valid = labels_valid(b["env"], b["env_pad"], b["gripper"], cfg.label_max_step)
        loss, info = forecast_loss(
            net(*tokens(b)), b["env"][..., :3] - b["state"][:, None, :3],
            b["env"][:, 0, -3:], valid,
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        log.append(info["Forecast/ErrorCm"])
        if (step + 1) % args.log_every == 0:
            print(f"step {step + 1}/{args.steps} loss {loss.item():.3f} train error "
                  f"{np.mean(log[-args.log_every:]):.2f} cm, "
                  f"{(step + 1) / (time.time() - tick):.1f} it/s", flush=True)
    # The last step is the result: the test episodes are never used to pick one
    torch.save(net.state_dict(), out / "forecaster.pt")
    net.eval()
    if args.fold is not None:  # forecasts for episodes this network has never seen
        for i in range(args.fold, len(list(folder.glob("part*.npz"))), 2):
            pos, log_sigma = predict(net, tokens, Cache(folder, [i]))
            np.savez(out / f"part{i:04d}.npz", pos=pos, log_sigma=log_sigma)
    pred, log_sigma = predict(net, tokens, test)
    np.savez(out / "test_forecast.npz", pos=pred, log_sigma=log_sigma)
    phases = {}
    for ep in np.unique(test.all["ep"]).tolist():
        path = f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
        phases[ep] = approach_phase(pathlib.Path(args.data) / path)[2:]
    result = summarize(aim_errors(test, pred, cfg.label_max_step, phases))
    (out / "result.json").write_text(json.dumps({"args": vars(args), "aim_cm": result}, indent=1))
    for ms, r in result.items():
        print(ms, "ms", r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--fold", type=int, choices=[0, 1], default=None,
                        help="train on the other half, write forecasts for this half")
    parser.add_argument("--constant_velocity", action="store_true")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
