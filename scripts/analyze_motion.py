"""How fast does the object position expire? Uses trajectories only, no video or model.

    python scripts/analyze_motion.py DOM_DIR

Error of a constant-velocity estimate from the true position and velocity, either made
once when the plan starts (stale) or remade during execution (refreshed). With true
states as input, this is the best case for the refresh, not the result of a model.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd

DT = 0.04


def approach_phases(root):
    """Position, velocity and frame range until the gripper closes."""
    for path in sorted(pathlib.Path(root).rglob("*.parquet")):
        data = pd.read_parquet(path)
        action = np.stack(data["action"])
        env = np.stack(data["observation.environment_state"])
        pos, vel = env[:, :3], env[:, -3:]
        moved = np.linalg.norm(action[:, :3] - action[0, :3], axis=1) > 0.01
        jump = np.linalg.norm(np.diff(pos, axis=0), axis=1) > 0.06  # another object
        ends = [np.flatnonzero(jump)[:1] + 1]
        ends += [np.flatnonzero(action[:, 6] < 0)[:1]]
        ends += [np.flatnonzero(pos[:, 2] > pos[0, 2] + 0.03)[:1]]
        end = int(min(np.concatenate([*ends, [len(pos)]])))
        start = int(np.argmax(moved)) if moved.any() else end
        yield pos, vel, start, end


def main(args):
    phases = list(approach_phases(args.data))
    if not phases:
        raise SystemExit(f"No trajectories in {args.data}")
    print(f"{len(phases)} episodes, objects faster than {args.min_speed} m/s, mean / p90 cm")
    for latency in (0, 2, 4, 6, 8):
        stale, fresh = [], []
        for pos, vel, start, end in phases:
            for t in range(start, end - latency - args.execute - args.lead):
                if np.linalg.norm(vel[t]) < args.min_speed:
                    continue
                for step in range(t + latency, t + latency + args.execute):
                    goal = step + args.lead
                    for t0, out in ((t, stale), (max(t, step - args.fast_latency), fresh)):
                        guess = pos[t0] + vel[t0] * (goal - t0) * DT
                        out.append(100 * np.linalg.norm(guess - pos[goal]))
        if stale:
            text = [f"{np.mean(x):.2f} / {np.percentile(x, 90):.2f}" for x in (stale, fresh)]
            print(f"latency {latency * 40:3d} ms: stale {text[0]}, refreshed {text[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("--min_speed", type=float, default=0.15)
    parser.add_argument("--execute", type=int, default=8, help="steps used per chunk")
    parser.add_argument("--lead", type=int, default=6, help="steps from command to effect")
    parser.add_argument("--fast_latency", type=int, default=2)
    main(parser.parse_args())
