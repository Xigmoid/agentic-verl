"""noise floor δ_min(PLAN M2):同配置多 seed + 配对 bootstrap。

dev 集固定子集上,以不同 seed 跑 m 次评测 → resolved 率的样本标准差与 95% CI;
δ_min = 两次独立评测 resolved 差异的 95% 分位 —— 显著性判据:Δresolved > δ_min。

Usage: python -m mswe_verl.eval.noise_floor --scores s1.json s2.json s3.json
  scores file: {"resolved": 0.185, "n": 200, "per_instance": {iid: 0/1}}
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def paired_bootstrap_delta(a: list[int], b: list[int], n_boot: int = 10_000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        ia = [rng.randrange(len(a)) for _ in range(len(a))]
        ib = [rng.randrange(len(b)) for _ in range(len(b))]
        deltas.append(np.mean([a[i] for i in ia]) - np.mean([b[i] for i in ib]))
    deltas = np.abs(np.array(deltas))
    return {
        "delta_mean": float(np.mean(deltas)),
        "delta_q95": float(np.quantile(deltas, 0.95)),
        "delta_max": float(np.max(deltas)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    runs = []
    for p in args.scores:
        obj = json.loads(Path(p).read_text())
        runs.append(obj)
        print(f"{p}: resolved={obj['resolved']:.3f} (n={obj['n']})")
    if len(runs) < 2:
        print("need >= 2 score files")
        return 1
    base = runs[0]
    report = {"m": len(runs), "resolved_values": [r["resolved"] for r in runs],
              "pairwise_delta_q95": {}}
    for i, other in enumerate(runs[1:], 1):
        d = paired_bootstrap_delta(base["per_instance"], other["per_instance"], n_boot=args.n_boot)
        report["pairwise_delta_q95"][f"run0_vs_run{i}"] = round(d["delta_q95"], 4)
    deltas = [v for v in report["pairwise_delta_q95"].values()]
    report["delta_min"] = round(max(deltas), 4)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
