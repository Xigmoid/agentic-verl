"""D8: base-model difficulty bucketing (plan §3.6 bucket.py).

Runs the base model (via mini runner or a vLLM endpoint) on candidate tasks,
computes per-task pass_rate over K samples, buckets:
  pass_rate == 0        → drop (no positive gradient signal)
  0 < pass_rate < 0.9   → main training pool
  pass_rate >= 0.9      → drop (saturated)
Also emits the P(>=1 positive) = 1-(1-p)^K curve data for K in {4,8,16}.

Two entry modes:
  --preds preds.json   (mini-swe-agent runner output preds.json, resolve labels via verifier)
  --pass-rate-file f.json (precomputed instance_id -> pass_rate, e.g. from a previous run)

Usage: python -m mswe_verl.data.bucket --tasks data/tasks.parquet --pass-rate-file pr.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def p_at_least_one_positive(pass_rates: list[float], k: int) -> float:
    return 1.0 - sum((1.0 - p) ** k for p in pass_rates) / max(1, len(pass_rates))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(ROOT / "data" / "tasks.parquet"))
    ap.add_argument("--pass-rate-file", required=True, help="json: instance_id -> pass_rate")
    ap.add_argument("--out", default=str(ROOT / "data" / "tasks_bucketed.parquet"))
    ap.add_argument("--drop-at", type=float, default=0.9)
    args = ap.parse_args()

    tasks = pd.read_parquet(args.tasks)
    rates = json.load(open(args.pass_rate_file))
    tasks["pass_rate"] = tasks["instance_id"].map(rates)
    unknown = tasks["pass_rate"].isna().sum()
    print(f"tasks: {len(tasks)}, without pass_rate: {unknown} (kept as unrated, excluded from pool)")

    rated = tasks.dropna(subset=["pass_rate"]).copy()
    pool = rated[(rated.pass_rate > 0) & (rated.pass_rate < args.drop_at)]
    dropped_zero = int((rated.pass_rate == 0).sum())
    dropped_easy = int((rated.pass_rate >= args.drop_at).sum())
    curve = {f"K={k}": round(p_at_least_one_positive(list(pool.pass_rate), k), 4) for k in (4, 8, 16)}
    stats = {
        "rated": len(rated), "pool": len(pool), "dropped_zero": dropped_zero,
        "dropped_easy": dropped_easy, "mean_pass_rate_pool": round(float(pool.pass_rate.mean()), 4),
        "p_at_least_one_positive": curve,
    }
    pool.to_parquet(args.out)
    Path(args.out.replace(".parquet", "_stats.json")).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"pool -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
