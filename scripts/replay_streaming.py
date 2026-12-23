"""Real-time replay: recorded frames are fed at the control rate to the streaming policy.

    python scripts/replay_streaming.py -p CKPT -d DOM_DIR --out FILE.json [--no_refresh]

Unlike train_feedback.py, latencies are the real ones of this machine and the commands
come from the deployed processes. "planned" is the same plan without the correction, from
the same run. Needs a machine that is otherwise idle. The recording does not react to the
commands, so this measures the commands, not the success rate.
"""

import argparse
import json
import logging
import os
import pathlib
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils.helpers
from analyze_motion import approach_phase
from cache_features import decode
from utils.instruction_generator import InstructionGenerator

DT, LEAD_IN = 0.04, 15  # frames before the arm moves


def load_policy(path, refresh):
    cfg = utils.helpers.get_policy_cfg(cfg_file=pathlib.Path(path) / "config.json")
    cfg.enable_streaming, cfg.refresh = True, refresh
    name = json.loads((pathlib.Path(path) / "config.json").read_text())["type"]
    return utils.helpers.get_policy_class(name).get_streaming_model(path, cfg)


def read(root, ep, cameras, tasks):
    chunk, name = f"chunk-{ep // 1000:03d}", f"episode_{ep:06d}"
    path = root / "data" / chunk / f"{name}.parquet"
    pos, vel, start, end = approach_phase(path)
    first = max(0, start - LEAD_IN)
    if end - start < 10:
        return None
    data = pd.read_parquet(path)
    state = np.stack(data["observation.state"]).astype(np.float32)
    frames = {c: decode(root / "videos" / chunk / c / f"{name}.mp4", range(first, end))
              for c in cameras}
    text = InstructionGenerator.generate_instruction(tasks[int(data["task_index"].iloc[0])])
    batches = []
    for i in range(first, end):
        pair = [max(first, i - 2), i]
        batch = {c: torch.from_numpy(np.stack([f[j] for j in pair])).permute(0, 3, 1, 2)[None]
                 .contiguous().float() / 255 for c, f in frames.items()}
        batch.update({"observation.state": torch.from_numpy(state[pair])[None], "task": [text],
                      "index": i - first, "dt_scale": 1.0})
        batches.append(batch)
    expert = np.stack(data["action"])[first:end, :3]
    speed = np.linalg.norm(vel[first:end], axis=1)
    return batches, expert, speed, start - first


def main(args):
    random.seed(0)
    root = pathlib.Path(args.data)
    tasks = {}
    with open(root / "meta" / "tasks.jsonl") as fp:
        for line in fp:
            row = json.loads(line)
            tasks[row["task_index"]] = row["task"]
    policy = load_policy(args.pretrained, not args.no_refresh)
    seen, finalize = {}, policy._finalize_action

    def record(entry):
        latest = policy._corrector.latest if hasattr(policy, "_corrector") else None
        seen.update(planned=entry["action"].clone(), index=entry["index"],
                    plan=entry["plan"].index if entry["plan"] else None,
                    fresh=latest.index if latest else None)
        return finalize(entry)

    policy._finalize_action = record
    rows = []
    for ep in list(range(0, 207_306, 1000))[:: args.every]:
        item = read(root, ep, list(policy.config.image_features), tasks)
        if item is None:
            continue
        batches, expert, speed, start = item
        policy.reset()
        tick = time.perf_counter()
        for i, batch in enumerate(batches):
            action = policy.select_action(batch)
            if action is not None and i >= start:
                goal = torch.from_numpy(expert[i]).float()
                rows.append((
                    ep, i, seen["index"], -1 if seen["plan"] is None else i - seen["plan"],
                    -1 if seen["fresh"] is None else i - seen["fresh"], speed[i],
                    *(100 * float((a[0, :3] - goal).norm()) for a in (seen["planned"], action)),
                ))
            late = time.perf_counter() - tick - (i + 1) * DT
            if late > DT:
                logging.warning("episode %d step %d is %.0f ms late", ep, i, 1e3 * late)
            time.sleep(max(0, -late))
        time.sleep(0.5)  # let the running inference finish before the next episode
    policy.worker.terminate()
    if hasattr(policy, "fast_worker"):
        policy.fast_worker.terminate()

    r = np.array(rows)
    assert (r[:, 1] == r[:, 2]).all(), "an action was executed at the wrong step"
    result = {"args": vars(args), "steps": len(r), "plan_age_steps": round(float(r[:, 3].mean()), 1),
              "forecast_age_steps": round(float(r[:, 4].mean()), 1)}
    for name, mask in {"all": r[:, 5] >= 0, "moving": r[:, 5] >= 0.15}.items():
        q = r[mask]
        per = np.stack([q[q[:, 0] == e, 6:].mean(0) for e in np.unique(q[:, 0])])
        pick = np.random.default_rng(0).integers(0, len(per), (2000, len(per)))
        boot = per[pick].mean(1)
        change = np.percentile(100 * (boot[:, 1] / boot[:, 0] - 1), [2.5, 97.5])
        result[name] = {"episodes": len(per), "planned_cm": round(float(per[:, 0].mean()), 2),
                        "executed_cm": round(float(per[:, 1].mean()), 2),
                        "change_ci95_pct": change.round(1).tolist()}
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))
    np.save(pathlib.Path(args.out).with_suffix(".npy"), r)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--pretrained", required=True)
    parser.add_argument("-d", "--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no_refresh", action="store_true")
    parser.add_argument("--every", type=int, default=1, help="use every n-th test episode")
    main(parser.parse_args())
