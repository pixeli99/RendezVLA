"""Download a random subset of DOM. Safe to stop and run again.

    python scripts/download_dom_subset.py OUT_DIR [--train 10000] [--limit N]

Episodes with index % 1000 == 0 are the test split of the original code; all of them are
fetched. Set HF_ENDPOINT to use a mirror.
"""

import argparse
import concurrent.futures
import os
import pathlib
import random
import threading
import time

import requests

TOTAL = 207_306
CAMERAS = ("wrist_cam", "opst_cam")
_local = threading.local()


def episode_files(ep):
    chunk, name = f"chunk-{ep // 1000:03d}", f"episode_{ep:06d}"
    yield f"data/{chunk}/{name}.parquet"
    for cam in CAMERAS:
        yield f"videos/{chunk}/observation.images.{cam}/{name}.mp4"


def fetch(base, out, name, tries=6):
    target = out / name
    if target.exists():
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    error = None
    for attempt in range(tries):
        try:
            with _local.session.get(f"{base}/{name}", timeout=(10, 60)) as r:
                r.raise_for_status()
                size = r.headers.get("Content-Length")
                if size and "Content-Encoding" not in r.headers:
                    if int(size) != len(r.content):
                        raise OSError("truncated")
                part.write_bytes(r.content)
                part.replace(target)
                return len(r.content)
        except (requests.RequestException, OSError) as e:
            error = e
            time.sleep(min(60, 2**attempt) * (0.5 + random.random()))
    raise RuntimeError(f"{name}: {error}")


def main(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    base = f"{endpoint}/datasets/hzxie/DOM/resolve/main"
    test = list(range(0, TOTAL, 1000))
    train = [e for e in range(TOTAL) if e % 1000]
    random.Random(0).shuffle(train)  # a smaller --train is a prefix of a larger one
    train = train[: args.train]
    (out / "train_order.txt").write_text("\n".join(map(str, train)))
    names = ["meta/info.json", "meta/tasks.jsonl"]
    names += [f for ep in test + train for f in episode_files(ep)]
    names = names[: args.limit]

    start, done, size, failed = time.time(), 0, 0, []
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(fetch, base, out, n) for n in names]
        for job in concurrent.futures.as_completed(jobs):
            try:
                size += job.result()
            except RuntimeError as e:
                failed.append(str(e))
            done += 1
            if done % 500 == 0 or done == len(names):
                secs = time.time() - start
                print(f"{done}/{len(names)} files, {size / 1e9:.2f} GB, "
                      f"{size / 1e6 / secs:.1f} MB/s, {len(failed)} failed", flush=True)
    for line in failed[:20]:
        print("FAILED", line, flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--train", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    main(parser.parse_args())
