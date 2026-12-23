#!/usr/bin/env python3
"""D1: pull D1-D4 dataset metadata + samples → data/raw/.

Datasets (plan §3.6):
  D1: SWE-Gym/SWE-Gym          (train)
  D2: SWE-bench/SWE-smith      (train)
  D3: nebius/SWE-rebench       (train)
  D4: SWE-smith teacher trajectories (66k) — source TBD by调研 doc; here we pull
      the SWE-smith trajectory corpus candidates for D4 selection.

Saves one parquet per dataset (full metadata) + a JSON summary (rows, columns,
revision id) under $ROOT/data/raw/. Idempotent: skips files already on disk unless
--force. SHA256 of each parquet recorded in the summary (contamination.py / ledger
consume these).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

# HF 直连不可达:强制走镜像(本机网络约定,见 IMPLEMENTATION_PLAN.md §0)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw"

DATASETS = {
    "d2_swe_smith": ("SWE-bench/SWE-smith", None),
    "d3_swe_rebench": ("nebius/SWE-rebench", None),
    "d1_swe_gym": ("SWE-Gym/SWE-Gym", None),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "datasets_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for name, (repo, split) in DATASETS.items():
        out_path = OUT / f"{name}.parquet"
        if out_path.exists() and not FORCE:
            print(f"[skip] {name} exists: {out_path}")
            continue
        print(f"[pull] {repo} (split={split or 'all'}) ...", flush=True)
        ds = load_dataset(repo, split=split) if split else load_dataset(repo)
        for s in ds:
            df = ds[s].to_pandas()
            part = out_path.with_suffix(f".{s}.parquet")
            df.to_parquet(part)
            print(f"  {s}: {len(df)} rows -> {part.name}")
            summary[f"{name}.{s}"] = {
                "repo": repo,
                "rows": len(df),
                "columns": list(df.columns),
                "sha256": sha256_file(part),
            }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    FORCE = "--force" in sys.argv
    raise SystemExit(main())
