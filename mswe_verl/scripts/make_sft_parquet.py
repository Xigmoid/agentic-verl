#!/usr/bin/env python
"""Convert solved smith trajectories (jsonl) into verl MultiTurnSFTDataset parquet.

- No-think batch: sft_success_shard[0-9].jsonl      -> enable_thinking=False rows
- Thinking batch: sft_success_shard*-think.jsonl    -> enable_thinking=True rows
Drops samples whose token length exceeds --max-tokens.
"""
from __future__ import annotations
import os

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

OUT_DIR = Path(__file__).resolve().parents[1] / "data/sft"
MODEL = os.environ.get("MODEL_PATH", "Qwen/Qwen3-8B")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=30720)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    if args.thinking:
        files = sorted(glob.glob(str(OUT_DIR / "sft_success_shard*-think.jsonl")))
        out_path = Path(args.out or OUT_DIR / "smith_think_train.parquet")
    else:
        files = sorted(glob.glob(str(OUT_DIR / "sft_success_shard[0-9].jsonl")))
        out_path = Path(args.out or OUT_DIR / "smith_nothink_train.parquet")

    rows = []
    seen = set()
    for f in files:
        for line in open(f):
            d = json.loads(line)
            iid = d["instance_id"]
            if iid in seen or not d.get("messages"):
                continue
            seen.add(iid)
            # keep only standard chat roles; drop empty synthetic markers (e.g. role "exit")
            msgs = [
                m
                for m in d["messages"]
                if m.get("role") in ("system", "user", "assistant") and (m.get("content") or "").strip()
            ]
            # drop incomplete conversations: must end with the submit marker
            last_asst = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
            if last_asst is None or "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in (last_asst["content"] or ""):
                continue
            rows.append(
                {
                    "messages": msgs,
                    "enable_thinking": bool(args.thinking),
                    "instance_id": iid,
                    "image_name": d.get("image_name", ""),
                    "reward": 1.0,
                    "data_source": "swe_smith",
                }
            )

    kept, dropped = [], 0
    for r in rows:
        n_tok = len(tok.apply_chat_template(r["messages"], tokenize=True, chat_template_kwargs={"enable_thinking": r["enable_thinking"]}))
        if n_tok <= args.max_tokens:
            r["n_token"] = n_tok
            kept.append(r)
        else:
            dropped += 1

    df = pd.DataFrame(kept)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    print(f"files={len(files)} raw={len(rows)} kept={len(kept)} dropped_long={dropped} -> {out_path}")
    if len(df):
        print(f"token len: min={df.n_token.min()} med={int(df.n_token.median())} max={df.n_token.max()}")
        print(f"total assistant-training tokens: ~{int(df.n_token.sum()*0.3/1000)}k")


if __name__ == "__main__":
    main()
