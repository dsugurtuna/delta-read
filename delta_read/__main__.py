"""Small synthetic demonstration and offline slab-table replay CLI."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import plan, score
from .sampling import monte_carlo_benchmark


def demo() -> None:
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


def _coerce_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for rec in records:
        copied = dict(rec)
        for key in ("a", "b", "y", "sym", "ent"):
            copied[key] = np.asarray(copied[key], dtype=np.float64)
        out.append(copied)
    return out


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def replay_file(replay_path: Path, write_csvs: Path | None = None) -> dict[str, Any]:
    raw = json.loads(replay_path.read_text(encoding="utf-8"))
    bench_kw = {
        "include_disagreement_pps": True,
        "include_systematic_z": True,
        "include_proportionator_z": True,
    }
    if isinstance(raw, list):
        return monte_carlo_benchmark(_coerce_records(raw), **bench_kw)
    if not isinstance(raw, dict) or "pairs" not in raw:
        raise ValueError("Replay JSON must be a record list or a {models, pairs} mapping")

    pair_results = {
        pair_name: monte_carlo_benchmark(_coerce_records(recs), **bench_kw)
        for pair_name, recs in raw["pairs"].items()
    }
    if write_csvs is not None:
        write_csvs.mkdir(parents=True, exist_ok=True)
        if "models" in raw:
            model_rows = [
                {
                    "model": name,
                    "dice": f"{m['dice']:.4f}",
                    "distal_recall": f"{m['distal_recall']:.4f}",
                    "volume_rmse_ml": f"{m['vol_rmse_ml']:.3f}",
                    "ratio_rmse_ml_per_l": f"{m['ratio_rmse_ml_per_l']:.3f}",
                }
                for name, m in raw["models"].items()
            ]
            _write_csv(
                write_csvs / "models.csv",
                ["model", "dice", "distal_recall", "volume_rmse_ml", "ratio_rmse_ml_per_l"],
                model_rows,
            )

        all_pair_rows = []
        primary_rows = []
        primary_pair = next(iter(pair_results))
        for pair_name, res in pair_results.items():
            for bkey, pols in res["by_budget"].items():
                bpct = bkey.rstrip("%")
                for pol, st in pols.items():
                    sign = "" if st["sign_recovery_rate"] is None else f"{st['sign_recovery_rate'] * 100:.1f}"
                    vrf = "" if st["vrf_vs_uniform"] is None else f"{st['vrf_vs_uniform']:.2f}"
                    base_row = {
                        "budget_pct": bpct,
                        "policy": pol,
                        "bias_ml2": f"{st['bias']:.4f}",
                        "rmse_ml2": f"{st['rmse']:.4f}",
                        "sign_pct": sign,
                        "vrf_vs_uniform": vrf,
                    }
                    all_pair_rows.append(
                        {"pair": pair_name, "g_true_ml2": f"{res['g_true_mean']:.4f}", **base_row}
                    )
                    if pair_name == primary_pair and pol in (
                        "uniform",
                        "entropy",
                        "disagreement_only",
                        "delta_read",
                    ):
                        primary_rows.append(base_row)
        if primary_rows:
            _write_csv(
                write_csvs / "observed.csv",
                ["budget_pct", "policy", "bias_ml2", "rmse_ml2", "sign_pct", "vrf_vs_uniform"],
                primary_rows,
            )
        if all_pair_rows:
            _write_csv(
                write_csvs / "pairs.csv",
                ["pair", "g_true_ml2", "budget_pct", "policy", "bias_ml2", "rmse_ml2", "sign_pct", "vrf_vs_uniform"],
                all_pair_rows,
            )
    return {"pairs": pair_results}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay", type=Path, help="Replay a records.json or slabs.json file")
    ap.add_argument(
        "--write-csvs",
        type=Path,
        help="Optional directory to write regenerated CSV tables from a slabs.json replay",
    )
    args = ap.parse_args()
    if not args.replay:
        demo()
        return
    out = replay_file(args.replay, write_csvs=args.write_csvs)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
