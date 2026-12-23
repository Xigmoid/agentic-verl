#!/usr/bin/env python3
"""Build verl parquet for Search-R1 QA tasks (NQ / HotpotQA).

One row = one question (GRPO group anchor: the n rollouts of a row all
search the same question).

Sources:
  * --dataset nq|hotpotqa : downloads RUC-NLPIR/FlashRAG_datasets
                            (respects HF_ENDPOINT for the mirror)
  * --local-path FILE.jsonl : each line {"question": ..., "golden_answers": [...]}

Row schema (verl contract):
  prompt          = [system instructions, user question]
  agent_name      = "searchr1_agent"      (routes to our AgentLoop)
  data_source     = "searchr1"
  reward_model    = {"style": "rule", "ground_truth": {"target": [...]}}
  extra_info      = {index, question, target, split}
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random

import datasets
import pandas as pd

SYSTEM_PROMPT = (
    "Answer the given question.\n"
    "You must conduct reasoning inside <think> and </think> first every time you get new information.\n"
    "After reasoning, if you find you lack some knowledge, you can call a search "
    "engine by <search> query </search> and it will return the top searched "
    "results between <information> and </information>.\n"
    "You can search as many times as you want.\n"
    "If you find no further external knowledge needed, you can directly provide "
    "the answer inside <answer> and </answer>, without detailed illustrations. "
    "For example, <answer> Beijing </answer>.\n"
    "Every reply must contain exactly one action: either a <search> block or an "
    "<answer> block."
)


def _rows_from_flashrag(dataset: str, split: str, max_samples: int):
    ds = datasets.load_dataset("RUC-NLPIR/FlashRAG_datasets", dataset, split=split)
    if max_samples and max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))
    for i, ex in enumerate(ds):
        q = str(ex.get("question", "")).strip()
        answers = ex.get("golden_answers") or []
        if isinstance(answers, str):
            answers = [answers]
        if q and answers:
            yield i, q, [str(a) for a in answers]


def _rows_from_local(path: str, max_samples: int):
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and max_samples > 0 and i >= max_samples:
                break
            ex = json.loads(line)
            q = str(ex.get("question", "")).strip()
            answers = ex.get("golden_answers") or ex.get("target") or ex.get("answer") or []
            if isinstance(answers, str):
                answers = [answers]
            if q and answers:
                yield i, q, [str(a) for a in answers]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["nq", "hotpotqa"], default="nq")
    ap.add_argument("--local-path", default=None, help="jsonl with question/golden_answers")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--train-samples", type=int, default=8000)
    ap.add_argument("--val-samples", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def build(split: str, n: int, tag: str) -> pd.DataFrame:
        if args.local_path:
            rows = list(_rows_from_local(args.local_path, n))
        else:
            rows = list(_rows_from_flashrag(args.dataset, split, n))
        records = []
        for idx, q, answers in rows:
            records.append(
                {
                    "data_source": "searchr1",
                    "agent_name": "searchr1_agent",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Question: {q}"},
                    ],
                    "ability": "qa",
                    "reward_model": {"style": "rule", "ground_truth": {"target": answers}},
                    "extra_info": {
                        "index": idx,
                        "question": q,
                        "target": answers,
                        "split": tag,
                    },
                }
            )
        df = pd.DataFrame(records)
        print(f"[preprocess] {tag}: {len(df)} rows -> {args.dataset}")
        return df

    if args.local_path:
        train_df = build("train", args.train_samples, "train")
        val_df = build("val", args.val_samples, "val")
    else:
        train_df = build("train", args.train_samples, "train")
        val_df = build("test", args.val_samples, "val")

    if len(train_df) > args.train_samples:
        train_df = train_df.sample(n=args.train_samples, random_state=args.seed).reset_index(drop=True)

    train_df.to_parquet(out_dir / "searchr1_train.parquet")
    val_df.to_parquet(out_dir / "searchr1_val.parquet")
    print(f"[preprocess] wrote {len(train_df)} train / {len(val_df)} val -> {out_dir}")
    if len(val_df):
        print("[preprocess] example row:")
        print(json.dumps(val_df.iloc[0].to_dict(), ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
