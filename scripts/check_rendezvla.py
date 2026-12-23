"""End-to-end check on a released DynamicVLA checkpoint and a local DOM subset.

    python scripts/check_rendezvla.py --ckpt DIR --data DIR [--train_steps 60]

Checks that RendezVLA equals its base before training, that training moves both losses,
that checkpoints survive a round trip, and how long the slow and fast paths take.
It says nothing about success rates.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time

import safetensors.torch
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import utils.datasets
import utils.helpers as H

FEATURES = [
    "observation.images.opst_cam",
    "observation.images.wrist_cam",
    "observation.state",
    "observation.environment_state",
    "action",
]


def load(path, cls=None, **overrides):
    cfg = json.load(open(os.path.join(path, "config.json")))
    if cls:
        cfg["type"] = cls
    with tempfile.NamedTemporaryFile("w", suffix=".json") as fp:
        json.dump({**cfg, **overrides}, fp)
        fp.flush()
        policy_cfg = H.get_policy_cfg(cfg_file=fp.name)
    policy = H.get_policy_class(cfg["type"]).from_pretrained(path, config=policy_cfg)
    return policy.cuda().eval()


def dataset(root, split):
    ds = utils.datasets.LeRobotDataset(
        repo_id="local/DOM",
        split=split,
        pin_memory=False,
        delta_action=True,
        root=root,
        required_features=FEATURES,
        delta_timestamps={
            "action": list(range(20)),
            "observation": [-2, 0],
            "environment": list(range(28)),
        },
    )
    return ds


def read(ds, indices):
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return list(pool.map(ds.__getitem__, indices))


def collate(items):
    batch = torch.utils.data.default_collate(items)
    return {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


@torch.no_grad()
def predict(policy, batch, noise):
    policy.reset()
    return policy.predict_action_chunk(dict(batch), noise.clone())


def main(args):
    torch.manual_seed(0)
    test, train = dataset(args.data, "test"), dataset(args.data, "train")
    batch = collate(read(test, range(10, len(test) - 20, 12)))
    n = len(batch["action"])
    noise = torch.randn(n, 20, 32, device="cuda")

    base, ours = load(args.ckpt), load(args.ckpt, "rendezvla")
    a, b = predict(base, batch, noise), predict(ours, batch, noise)
    print(f"[identity] max |base - ours| = {(a - b).abs().max():.2e}")
    assert torch.equal(a, b)

    # Fewer denoising steps on the released weights, no training
    ok = ~batch["action_is_pad"]
    for steps in (10, 4, 2, 1):
        base.config.num_steps = steps
        pred = predict(base, batch, noise)
        err = (pred - batch["action"])[..., :3].norm(dim=-1)[ok].mean() * 100
        one = {k: v[:1] if isinstance(v, (torch.Tensor, list)) else v for k, v in batch.items()}
        ts = []
        for _ in range(8):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            predict(base, one, noise[:1])
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - tick)
        print(f"[steps {steps:2d}] position error {err:.2f} cm, latency {1e3 * sorted(ts)[4]:.0f} ms")
    del base

    # Short training run
    for p in ours.model.vlm_with_expert.vlm.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in ours.parameters() if p.requires_grad], lr=1e-4)
    order = torch.randperm(len(train))
    pool = read(train, order[:192].tolist())
    log = []
    ours.train()
    for step in range(args.train_steps):
        idx = torch.randint(len(pool), (16,)).tolist()
        loss, info = ours.forward(collate([pool[i] for i in idx]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append((info["action_loss"], info["Forecast/ErrorCm"]))
    k = max(1, args.train_steps // 5)
    head, tail = torch.tensor(log[:k]).mean(0), torch.tensor(log[-k:]).mean(0)
    print(f"[train] action loss {head[0]:.4f} -> {tail[0]:.4f}, "
          f"forecast error {head[1]:.1f} -> {tail[1]:.1f} cm (training frames)")
    assert tail[1] < head[1]
    assert ours.model.rendezvous.out.weight.abs().max() > 0
    ours.eval()

    # Round trip, and a damaged checkpoint must not load
    trained = predict(ours, batch, noise)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = json.load(open(os.path.join(args.ckpt, "config.json")))
        json.dump({**cfg, "type": "rendezvla"}, open(f"{tmp}/config.json", "w"))
        state = {k: v.contiguous() for k, v in ours.state_dict().items()}
        safetensors.torch.save_file(state, f"{tmp}/model.safetensors")
        again = load(tmp)
        # torch.matmul picks its kernel by requires_grad, so freeze the same parameters
        for p in again.model.vlm_with_expert.vlm.parameters():
            p.requires_grad_(False)
        assert torch.equal(trained, predict(again, batch, noise))
        state.pop("model.forecaster.queries")
        safetensors.torch.save_file(state, f"{tmp}/model.safetensors")
        try:
            load(tmp)
        except RuntimeError:
            print("[checkpoint] round trip ok, damaged file rejected")
        else:
            raise AssertionError("a damaged checkpoint was accepted")

    # The fast path must agree with the forecast the plan is conditioned on
    obs = {k: v for k, v in batch.items() if k.startswith("observation.") or k == "task"}
    obs.update(index=0, episode=0)
    fast = again.forecast_track(obs)
    raw = batch["observation.state"][:, -1]
    with torch.no_grad():
        acts = again._get_action_chunk(again._prepare_batch({**obs, "raw_state": raw}), noise)
    plan = again._plan_info({**obs, "raw_state": raw}, acts)
    assert torch.equal(fast.pos, plan.pos)

    one = {k: v[:1] if isinstance(v, (torch.Tensor, list)) else v for k, v in obs.items()}
    calls = {
        "plan": lambda: predict(again, one, noise[:1]),
        "refresh": lambda: again.forecast_track(one),
    }
    for name, call in calls.items():
        ts = []
        for _ in range(12):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            call()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - tick)
        print(f"[latency] {name}: {1e3 * sorted(ts)[6]:.0f} ms")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--train_steps", type=int, default=60)
    main(parser.parse_args())
