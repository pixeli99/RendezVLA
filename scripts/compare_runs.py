"""Paired comparison of two evaluation runs, resampling environments, not trials.

    python scripts/compare_runs.py BASELINE_DIR OURS_DIR

Reads the "<env>-MMDD-HHMMSS-SUCCESS|FAIL.mp4" names that `evaluate.py --save` writes.
Every trial of an environment restarts from the same seed, so trials are not independent;
the environment is the unit of the bootstrap.
"""

import argparse
import collections
import pathlib
import re

import numpy as np

NAME = re.compile(r"(.+)-\d{4}-\d{6}-(SUCCESS|FAIL)$")


def success_rates(folder):
    trials = collections.defaultdict(list)
    for path in pathlib.Path(folder).rglob("*.mp4"):
        match = NAME.match(path.stem)
        if match:
            trials[match[1]].append(match[2] == "SUCCESS")
    if not trials:
        raise SystemExit(f"No evaluation videos in {folder}")
    return {env: float(np.mean(v)) for env, v in trials.items()}


def paired_bootstrap(a, b, n=10_000, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    pick = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    diff = b[pick].mean(1) - a[pick].mean(1)
    return b.mean() - a.mean(), *np.percentile(diff, [2.5, 97.5])


def main(args):
    base, ours = success_rates(args.baseline), success_rates(args.ours)
    if set(base) != set(ours):
        raise SystemExit(f"Different environments: {sorted(set(base) ^ set(ours))}")
    envs = sorted(base)
    a, b = [base[e] for e in envs], [ours[e] for e in envs]
    diff, low, high = paired_bootstrap(a, b)
    print(f"{len(envs)} environments: {np.mean(a):.2%} -> {np.mean(b):.2%}")
    print(f"difference {100 * diff:+.2f} points, 95% CI [{100 * low:+.2f}, {100 * high:+.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("ours")
    main(parser.parse_args())
