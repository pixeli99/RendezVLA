"""Store the frozen vision tokens of DOM frames, so the forecaster trains without video.

    python scripts/cache_features.py --ckpt CKPT --data DOM_DIR --out CACHE --split train

Frames with a closed gripper are skipped: the forecast loss ignores them anyway.
There is no colour augmentation in the cache.
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import sys

import av
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import utils.helpers
from utils.instruction_generator import InstructionGenerator

FUTURE, CHUNK, LANG = 28, 20, 48


def load_policy(path):
    """RendezVLA on top of a DynamicVLA or RendezVLA checkpoint directory."""
    cfg = json.load(open(os.path.join(path, "config.json")))
    cfg.update(type="rendezvla", forecast_horizon=FUTURE)
    tmp = pathlib.Path(f"/tmp/rendezvla-config-{os.getpid()}.json")
    tmp.write_text(json.dumps(cfg))
    try:
        policy_cfg = utils.helpers.get_policy_cfg(cfg_file=tmp)
    finally:
        tmp.unlink()
    cls = utils.helpers.get_policy_class("rendezvla")
    return cls.from_pretrained(path, config=policy_cfg).cuda().eval()


def decode(path, wanted):
    frames, wanted = {}, set(wanted)
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1  # parallel over episodes instead
        for i, frame in enumerate(video.decode(stream)):
            if i in wanted:
                frames[i] = frame.to_ndarray(format="rgb24")
            if len(frames) == len(wanted):
                break
    return frames


def read_episode(root, ep, cameras, stride):
    chunk, name = f"chunk-{ep // 1000:03d}", f"episode_{ep:06d}"
    data = pd.read_parquet(root / "data" / chunk / f"{name}.parquet")
    action = np.stack(data["action"]).astype(np.float32)
    env = np.stack(data["observation.environment_state"]).astype(np.float32)
    state = np.stack(data["observation.state"]).astype(np.float32)
    n = len(data)
    steps = [t for t in range(0, n, stride) if action[t, 6] >= 0]
    if not steps:
        return None
    pairs = [(max(0, t - 2), t) for t in steps]
    images = {}
    for cam in cameras:
        path = root / "videos" / chunk / cam / f"{name}.mp4"
        frames = decode(path, [i for p in pairs for i in p])
        images[cam] = np.stack([[frames[i] for i in p] for p in pairs])
    future = np.array(steps)[:, None] + np.arange(FUTURE)
    chunk_steps = np.minimum(future[:, :CHUNK], n - 1)
    return {
        "images": images,
        "task": int(data["task_index"].iloc[0]),
        "ep": np.full(len(steps), ep),
        "t": np.array(steps),
        "env": env[np.minimum(future, n - 1)],
        "env_pad": future >= n,
        "state": state[steps],
        "gripper": action[chunk_steps, 6],
    }


@torch.no_grad()
def encode(policy, item, instruction, batch=64):
    n = len(item["t"])
    out = []
    for i in range(0, n, batch):
        obs = {
            k: torch.from_numpy(v[i : i + batch]).cuda().permute(0, 1, 4, 2, 3).contiguous() / 255.0
            for k, v in item["images"].items()
        }
        images, _ = policy.prepare_images(obs)
        out.append(
            torch.cat([policy.model.vlm_with_expert.embed_image(x) for x in images], 1)
            .to(torch.float16).cpu()
        )
    tok = policy.language_tokenizer(
        instruction + "\n", padding="max_length", max_length=LANG, truncation=True
    )
    return torch.cat(out).numpy(), np.array(tok["input_ids"]), np.array(tok["attention_mask"])


def main(args):
    root, out = pathlib.Path(args.data), pathlib.Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        episodes = list(range(0, 207_306, 1000))
    else:
        episodes = [int(x) for x in (root / "train_order.txt").read_text().split()]
    tasks = {}
    with open(root / "meta" / "tasks.jsonl") as fp:
        for line in fp:
            row = json.loads(line)
            tasks[row["task_index"]] = row["task"]
    policy = load_policy(args.ckpt)
    cameras = list(policy.config.image_features)
    # Parts hold consecutive episodes of the order, so a prefix of parts is a smaller subset
    parts = [episodes[i : i + args.part] for i in range(0, len(episodes), args.part)]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for pi in range(args.shard, len(parts), args.shards):
            meta_path = out / f"part{pi:04d}.npz"
            if meta_path.exists():
                continue
            jobs = [pool.submit(read_episode, root, ep, cameras, args.stride) for ep in parts[pi]]
            tokens, metas = [], []
            for job in jobs:
                item = job.result()
                if item is None:
                    continue
                text = InstructionGenerator.generate_instruction(tasks[item["task"]])
                token, ids, mask = encode(policy, item, text)
                n = len(token)
                tokens.append(token)
                meta = {k: item[k] for k in ("ep", "t", "env", "env_pad", "state", "gripper")}
                meta.update(lang=np.tile(ids, (n, 1)), lang_mask=np.tile(mask, (n, 1)) > 0)
                metas.append(meta)
            np.save(out / f"part{pi:04d}.npy", np.concatenate(tokens))
            np.savez(meta_path, **{k: np.concatenate([m[k] for m in metas]) for k in metas[0]})
            print(f"part {pi + 1}/{len(parts)}: {sum(map(len, tokens))} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--part", type=int, default=100, help="episodes per file")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    main(parser.parse_args())
