#!/usr/bin/env python3
"""Merge per-GPU rejection-sampling shards into one deduped SFT jsonl."""

from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path("/sharedata/djx_oss/agentic_rl")
OUT_DIR = ROOT / "search_r1/data"
FINAL = OUT_DIR / "sft_rejection_27b.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="n used at sampling time")
    args = ap.parse_args()

    shards = sorted(OUT_DIR.glob("sft_rejection_27b_shard*.jsonl"))
    if not shards:
        raise SystemExit("no shard files found")

    best: dict[str, dict] = {}  # question -> trace (shortest asst wins)
    n_tasks_seen = 0
    for path in shards:
        kept = 0
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                kept += 1
                q = rec["question"]
                if q not in best or rec["extra_info"]["asst_chars"] < best[q]["extra_info"]["asst_chars"]:
                    best[q] = rec
        print(f"[merge] {path.name}: {kept} traces")

    with open(FINAL, "w") as f:
        for q in sorted(best):
            f.write(json.dumps(best[q], ensure_ascii=False) + "\n")

    turns = [r["extra_info"]["turns"] for r in best.values()]
    n_search = [r["extra_info"]["n_search"] for r in best.values()]
    print(f"[final] {len(best)} unique tasks -> {FINAL}")
    print(f"[final] avg turns={sum(turns) / len(turns):.2f} "
          f"avg searches={sum(n_search) / len(n_search):.2f}")


if __name__ == "__main__":
    main()
