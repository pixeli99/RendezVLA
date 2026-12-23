"""Store the action chunks of a released DynamicVLA for cached frames before the grasp.

    python scripts/cache_plans.py --ckpt CKPT --cache CACHE --data DOM_DIR --split train
"""

import argparse
import concurrent.futures
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_motion import approach_phase
from cache_features import load_policy
from train_forecaster import Cache, Tokens, to_cuda

LEAD_IN = 20  # also plans made shortly before the arm moves: every run starts with them


@torch.no_grad()
def plan(policy, tokens, cache, rows, batch=128, seed=0):
    """Absolute chunks [N, 20, 7] for cached frames."""
    gen = torch.Generator("cuda").manual_seed(seed)
    cfg, out = policy.config, []
    for i in range(0, len(rows), batch):
        b = to_cuda(cache.batch(rows[i : i + batch]))
        embs, valid = tokens(b)
        att = torch.zeros_like(valid)
        att[:, -1] = True  # the state token, as in _embed_prefix
        noise = torch.randn(len(embs), cfg.chunk_size, cfg.max_action_dim,
                            generator=gen, device="cuda")
        act, _ = policy.model.sample_from_prefix((embs, valid, att), noise)
        act = policy.unnormalize_outputs({"action": act[..., :7]})["action"].float()
        act[..., :6] += b["state"][:, None, :6]
        out.append(act.cpu().numpy())
    return np.concatenate(out)


def episode_info(root, ep):
    path = pathlib.Path(root) / f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
    action = np.stack(pd.read_parquet(path, columns=["action"])["action"])[:, :3]
    return ep, approach_phase(path)[2:], action


def main(args):
    folder = pathlib.Path(args.cache) / args.split
    out = pathlib.Path(args.out or args.cache) / f"plans_{args.split}_{args.denoise}"
    out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(args.ckpt)
    policy.config.num_steps = policy.model.config.num_steps = args.denoise
    tokens = Tokens(policy)
    numbers = range(len(list(folder.glob("part*.npz"))))[args.shard :: args.shards]
    for number in numbers[: args.limit]:
        path = out / f"part{number:04d}.npz"
        if path.exists():
            continue
        tick = time.time()
        cache = Cache(folder, [number])
        ep, t = cache.all["ep"], cache.all["t"]
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            info = list(pool.map(lambda e: episode_info(args.data, e), np.unique(ep).tolist()))
        phase, expert = {e: p for e, p, _ in info}, {e: a for e, _, a in info}
        rows = np.array([i for i, (e, s) in enumerate(zip(ep.tolist(), t.tolist()))
                         if phase[e][0] - LEAD_IN <= s < phase[e][1]])
        chunk = np.arange(policy.config.chunk_size)
        np.savez(
            path, row=rows, ep=ep[rows], t=t[rows], end=[phase[e][1] for e in ep[rows]],
            start=[phase[e][0] for e in ep[rows]],
            act=plan(policy, tokens, cache, rows, seed=number),
            expert=np.stack([expert[e][np.minimum(s + chunk, len(expert[e]) - 1)]
                             for e, s in zip(ep[rows], t[rows])]),
            state=cache.all["state"][rows, :3], speed=np.linalg.norm(
                cache.all["env"][rows, 0, -3:], axis=1),
        )
        print(f"part {number}: {len(rows)} plans, {time.time() - tick:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--denoise", type=int, default=10, help="denoising steps")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="parts to process")
    main(parser.parse_args())
