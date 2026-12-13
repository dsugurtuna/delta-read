"""Small synthetic demonstration with no downloads."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import plan, score
from .sampling import monte_carlo_benchmark


def demo():
    z, y, x = np.ogrid[:96, :24, :24]
    tube = (x - 12 - 2 * np.sin(z / 18)) ** 2 + (y - 12) ** 2
    truth = tube < (2.8 + 0.6 * np.cos(z / 7)) ** 2
    a = np.where(tube < 3.35**2, 0.9, 0.02)
    b = np.where(tube < 2.9**2, 0.9, 0.02)
    p = plan(a, b, spacing=(1, 1, 1), reads=4, seed=2026)
    obs = {lo: truth[lo:hi].sum() / 1000 for lo, hi in (s["z"] for s in p["slabs"])}
    ref = truth.sum() / 1000
    full = (p["a_ml"] - ref) ** 2 - (p["b_ml"] - ref) ** 2
    print("Synthetic volume, 96 × 24 × 24 voxels")
    print("Read intervals [start, stop)", [s["z"] for s in p["slabs"]])
    print("Sparse estimate (mL²)", round(score(p, obs), 6))
    print("Full label contrast (mL²)", round(full, 6))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", type=Path, help="Replay a pilot records.json file")
    args = ap.parse_args()
    if not args.replay:
        demo()
        return
    data = json.loads(args.replay.read_text())
    for rec in data:
        for key in ("a", "b", "y", "sym", "ent"):
            rec[key] = np.asarray(rec[key], dtype=np.float64)
    print(json.dumps(monte_carlo_benchmark(data), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
