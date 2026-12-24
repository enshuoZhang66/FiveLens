"""Measure CPU inference latency for saved Module B students without copying weights.

Run after training, preferably with no concurrent jobs:
    python experiments/D/benchmark_runtime.py --runs runs
Reported timing excludes image I/O and preprocessing; it covers one forward pass of the
already-normalized float tensor through the restored Pocket network in eval mode.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from lab.core import load  # noqa: E402
from lab.distill import Pocket, restore  # noqa: E402


@torch.inference_mode()
def measure(net, x, reps):
    for _ in range(20):
        net(x)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        net(x)
        times.append(1000 * (time.perf_counter() - t))
    arr = np.asarray(times)
    median_ms = float(np.median(arr))
    return {"reps": reps, "median_ms": round(median_ms, 6),
            "p10_ms": round(float(np.percentile(arr, 10)), 6),
            "p90_ms": round(float(np.percentile(arr, 90)), 6),
            "throughput_samples_s": round(len(x) * 1000 / median_ms, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--registry", type=Path, default=HERE / "registry.json")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    reg = json.loads(args.registry.read_text(encoding="utf8"))
    d = load(args.runs / "classroom" / "features.pt")
    rows = []
    for e in reg:
        s = load(args.runs / e["run"] / "student.pt")
        arms = ["CE", "Hard", "KL", "KD"] if e["variant"] == "t3_full" else ["KD"]
        for arm in arms:
            net = Pocket(s[arm]["state"]["anchors"])
            net.load_state_dict(s[arm]["state"])
            net.eval()
            for batch, reps in [(1, 300), (64, 120)]:
                x = d["x"][:batch].float() / 255
                stats = measure(net, x, reps)
                rows.append({"variant": e["variant"], "run": e["run"], "temperature": e["temperature"],
                             "geometry": e["geometry"], "arm": arm,
                             "params": sum(p.numel() for p in net.parameters() if p.requires_grad),
                             "batch": batch, "threads": args.threads, "device": "cpu",
                             "torch": torch.__version__, **stats})
                print(e["variant"], arm, "batch", batch, stats["median_ms"], "ms", flush=True)
    with (HERE / "runtime.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kd = [r for r in rows if r["variant"] == "t3_full" and r["arm"] == "KD"]
    print("rows", len(rows), "KD", [(r["batch"], r["median_ms"], r["throughput_samples_s"]) for r in kd])


if __name__ == "__main__":
    main()
