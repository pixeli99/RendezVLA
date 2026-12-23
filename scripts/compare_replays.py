"""Compare two runs of replay_streaming.py, paired by episode and step.

    python scripts/compare_replays.py BASELINE.npy OURS.npy
"""

import argparse

import numpy as np


def main(args):
    base, ours = ({(r[0], r[1]): r for r in np.load(p)} for p in (args.baseline, args.ours))
    for name, min_speed in (("all", 0.0), ("moving", 0.15)):
        keys = [k for k in base if k in ours and base[k][5] >= min_speed]
        ep = np.array([k[0] for k in keys])
        err = np.array([(base[k][7], ours[k][7]) for k in keys])
        per = np.stack([err[ep == e].mean(0) for e in np.unique(ep)])
        pick = np.random.default_rng(0).integers(0, len(per), (2000, len(per)))
        boot = per[pick].mean(1)
        ci = np.percentile(100 * (boot[:, 1] / boot[:, 0] - 1), [2.5, 97.5])
        (a, b), (ma, mb) = per.mean(0), np.median(per, 0)
        print(f"{name}: {len(per)} episodes, mean {a:.2f} -> {b:.2f} cm ({100 * (b / a - 1):+.0f}%, "
              f"95% CI {ci[0]:+.0f} to {ci[1]:+.0f}), median {ma:.2f} -> {mb:.2f} cm, "
              f"better in {np.mean(per[:, 1] < per[:, 0]):.0%} of episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("ours")
    main(parser.parse_args())
