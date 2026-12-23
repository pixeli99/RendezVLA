"""Released DynamicVLA + trained forecaster + trained feedback -> RendezVLA checkpoint.

    python scripts/assemble_checkpoint.py --ckpt CKPT --forecaster RUN --feedback RUN --out DIR
"""

import argparse
import json
import pathlib

import safetensors.torch
import torch

from cache_features import load_policy


def main(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = load_policy(args.ckpt)
    load = lambda run, name: torch.load(pathlib.Path(run) / name, weights_only=True)
    policy.model.forecaster.load_state_dict(load(args.forecaster, "forecaster.pt"))
    policy.model.feedback.load_state_dict(load(args.feedback, "feedback.pt")[0])
    state = {k: v.contiguous().cpu() for k, v in policy.state_dict().items()}
    safetensors.torch.save_file(state, out / "model.safetensors")
    cfg = json.loads((pathlib.Path(args.ckpt) / "config.json").read_text())
    cfg.update(type="rendezvla", forecast_horizon=policy.config.forecast_horizon, refresh=True,
               num_steps=args.denoise or policy.config.num_steps)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--forecaster", required=True)
    parser.add_argument("--feedback", required=True, help="output of train_feedback.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--denoise", type=int, default=None, help="denoising steps")
    main(parser.parse_args())
