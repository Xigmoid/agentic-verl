#!/usr/bin/env python3
"""Rejection sampling: build a Search-R1 SFT dataset from Qwen3.8-27B.

Data parallel, no tensor parallelism: each idle GPU runs its own 27B
instance (TP=1) as an independent process handling a shard of the tasks;
shard outputs are merged by merge_sft_shards.py.

Mirrors the RL agent-loop protocol exactly (same think/search/answer tags,
same <information> rendering, max 4 turns, top-3 retrieval), keeps
reward-1.0 branches (EM + valid format) — one trace per task.

Usage (per GPU process):
  CUDA_VISIBLE_DEVICES=5 python search_r1/rejection_sampling.py \
      --shard 0 --n-shards 3 [--n-tasks 5000] [--n 8] [--seed 42]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import random
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "search_r1/data/searchr1_train.parquet"
OUT_DIR = ROOT / "search_r1/data"

sys.path.insert(0, str(ROOT / "search_r1"))
from search_r1_rl import qa_reward, retriever  # noqa: E402

MODEL = os.environ.get("TEACHER_MODEL", "Qwen/Qwen3-32B")
MAX_TURNS = 4
PER_TURN_MAX_TOKENS = 512
MAX_MODEL_LEN = 8192

OBS_TEMPLATE = "<information>\n{docs}\n</information>"
EMPTY_OBS = "<information>\n(no results found)\n</information>"


async def batch_retrieve(queries: list[str]) -> list[list[dict]]:
    sem = asyncio.Semaphore(8)

    async def one(q: str) -> list[dict]:
        async with sem:
            return await retriever.search(q)

    return await asyncio.gather(*[one(q) for q in queries])


def render_ids(tok, msgs: list[dict]) -> list[int]:
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, enable_thinking=True
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    elif hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return list(ids)


def episode_text(asst_turns: list[str]) -> str:
    """Build the full episode for format/reward checking.

    The Qwen3.x template injects an empty think block into the generation
    prompt, so the model's raw output starts mid-think (no open tag).
    Prepending the open tag reconstructs the canonical episode exactly as
    it will be rendered at SFT/RL time.
    """
    t_open = "<" + "think" + ">"
    return "".join(t_open + "\n" + t for t in asst_turns)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=5000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    out_path = OUT_DIR / f"sft_rejection_27b_shard{args.shard}.jsonl"

    df = pd.read_parquet(DATA)
    rng = random.Random(args.seed)
    idx = rng.sample(range(len(df)), args.n_tasks)
    idx = [i for k, i in enumerate(idx) if k % args.n_shards == args.shard]
    tasks = df.iloc[idx].reset_index(drop=True)
    print(f"[data] shard {args.shard}/{args.n_shards}: {len(tasks)} tasks "
          f"(seed {args.seed})", flush=True)

    prompts, targets, questions = [], [], []
    for _, row in tasks.iterrows():
        gt = row["reward_model"]["ground_truth"]["target"]
        targets.append([str(g) for g in gt])
        questions.append(str(row["extra_info"]["question"]))
        prompts.append([dict(m) for m in row["prompt"]])
    n_tasks = len(prompts)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    try:
        from vllm import TokensPrompt
    except ImportError:
        from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.92,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=256,
        enable_prefix_caching=True,
    )
    sp = SamplingParams(n=1, temperature=args.temperature, top_p=1.0,
                        max_tokens=PER_TURN_MAX_TOKENS)

    loop = asyncio.new_event_loop()

    # traces[(ti, bi)] = {"msgs": [...], "asst": str, "done": bool, "correct": bool}
    traces = {
        (ti, bi): {"msgs": [], "asst": "", "done": False, "correct": False}
        for ti in range(n_tasks)
        for bi in range(args.n)
    }

    t_start = time.time()
    for turn in range(MAX_TURNS):
        keys = [k for k, tr in traces.items() if not tr["done"]]
        if not keys:
            break

        ids_list, valid_keys = [], []
        for k in keys:
            ids = render_ids(tok, prompts[k[0]] + traces[k]["msgs"])
            if len(ids) + PER_TURN_MAX_TOKENS <= MAX_MODEL_LEN:
                ids_list.append(ids)
                valid_keys.append(k)
        if not valid_keys:
            break
        print(f"[turn {turn}] generating {len(valid_keys)} branches "
              f"({len(keys) - len(valid_keys)} skipped, ctx)", flush=True)
        outs = llm.generate(
            prompts=[TokensPrompt(prompt_token_ids=i) for i in ids_list],
            sampling_params=sp,
            use_tqdm=(turn == 0),
        )

        to_search: list[tuple[tuple[int, int], str]] = []
        for k, out in zip(valid_keys, outs):
            tr = traces[k]
            text = out.outputs[0].text
            tr["msgs"].append({"role": "assistant", "content": text})
            action, payload = qa_reward.parse_turn(text)
            if action == "answer":
                tr["done"] = True
                tr["correct"] = qa_reward.em_check(payload, targets[k[0]])
            elif action == "search":
                to_search.append((k, payload))
            else:
                tr["msgs"].append({"role": "user", "content": qa_reward.FORMAT_ERROR_NUDGE})

        if to_search:
            t0 = time.time()
            docs_list = loop.run_until_complete(
                batch_retrieve([q for _, q in to_search])
            )
            for (k, _), docs in zip(to_search, docs_list):
                rendered = retriever.render_passages(docs)
                obs = OBS_TEMPLATE.format(docs=rendered) if rendered else EMPTY_OBS
                traces[k]["msgs"].append({"role": "user", "content": obs})
            print(f"[turn {turn}] retrieved {len(to_search)} queries "
                  f"in {time.time() - t0:.1f}s", flush=True)

    # ---- collect winners ----------------------------------------------------
    n_done = n_correct = n_valid = 0
    picked: dict[int, tuple[int, dict]] = {}
    for (ti, bi), tr in traces.items():
        if not tr["done"]:
            continue
        n_done += 1
        if not tr["correct"]:
            continue
        n_correct += 1
        asst_turns = [m["content"] for m in tr["msgs"] if m["role"] == "assistant"]
        full = episode_text(asst_turns)
        reward, info = qa_reward.compute_reward(full, targets[ti])
        if reward >= 0.999 and info["format_valid"]:
            n_valid += 1
            if ti not in picked or len(full) < picked[ti][2]:
                picked[ti] = (bi, tr, len(full))

    with open(out_path, "w") as f:
        for ti in sorted(picked):
            bi, tr, _ = picked[ti]
            rec = {
                "messages": prompts[ti] + tr["msgs"],
                "question": questions[ti],
                "target": targets[ti],
                "extra_info": {
                    "branch": bi,
                    "turns": sum(1 for m in tr["msgs"] if m["role"] == "assistant"),
                    "n_search": sum(1 for m in tr["msgs"]
                                    if m["role"] == "assistant" and "<search>" in m["content"]),
                    "asst_chars": sum(len(m["content"]) for m in tr["msgs"]
                                      if m["role"] == "assistant"),
                    "source": "rejection_qwen3.8-27b",
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[done] shard={args.shard} tasks={n_tasks} done={n_done} "
          f"correct={n_correct} kept={len(picked)} "
          f"({len(picked) / max(n_tasks, 1):.1%}) -> {out_path} "
          f"elapsed={time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
