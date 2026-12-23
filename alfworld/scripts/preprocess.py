#!/usr/bin/env python
"""Build the ALFWorld train/val parquet for verl.

One row == one game (task).  This is important for GRPO: verl groups the
``rollout.n`` samples of a row into one advantage group, so all samples of a
group must play the *same* game.  The game file is carried in
``extra_info.game_file`` and picked up by the agent loop.

Usage
-----
    python alfworld/scripts/preprocess.py --out-dir data
    python alfworld/scripts/preprocess.py --out-dir data --max-train 512 --val-size 64
    python alfworld/scripts/preprocess.py --out-dir data --task-types pick_and_place_simple
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alfworld_rl.prompts import REACT_SYSTEM_PROMPT  # noqa: E402

DEFAULT_DATA_ROOT = os.environ.get(
    "ALFWORLD_DATA_ROOT", "./data/alfworld/json_2.1.1"
)


def collect_games(split_dir: str, verbose: bool = True):
    """Return ``[(game_file, task_type), ...]`` for one ALFWorld split."""

    games = []
    for root, dirs, files in os.walk(split_dir, topdown=False):
        if "traj_data.json" not in files:
            continue
        # ALFWorld itself skips movable / sliced games
        if "movable" in root or "Sliced" in root:
            continue
        game_file = os.path.join(root, "game.tw-pddl")
        if not os.path.exists(game_file):
            continue
        # task type is encoded in the directory name, e.g.
        # pick_two_obj_and_place-TissueBox-None-SideTable-321
        task_type = os.path.basename(os.path.dirname(root)).split("-")[0]
        games.append((game_file, task_type))
    if verbose:
        print(f"[preprocess] {split_dir}: {len(games)} games")
    return games


def is_solvable(game_file: str) -> bool:
    try:
        with open(game_file) as f:
            data = json.load(f)
    except Exception:
        return False
    return bool(data.get("solvable", False))


def build_rows(games, split: str, limit: Optional[int] = None, check_solvable: bool = True):
    rows = []
    for game_file, task_type in games:
        if check_solvable and not is_solvable(game_file):
            continue
        rows.append(
            {
                "data_source": "alfworld",
                "agent_name": "alfworld_agent",
                "prompt": [{"role": "system", "content": REACT_SYSTEM_PROMPT}],
                "ability": "agent",
                "reward_model": {"style": "rule", "ground_truth": "1"},
                "extra_info": {
                    "split": split,
                    "index": len(rows),
                    "game_file": game_file,
                    "task_type": task_type,
                },
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="valid_unseen")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--task-types", default=None, help="comma separated task type prefixes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-solvable-check", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    train_dir = os.path.join(args.data_root, args.train_split)
    val_dir = os.path.join(args.data_root, args.val_split)
    for d in (train_dir, val_dir):
        if not os.path.isdir(d):
            raise SystemExit(f"[preprocess] split dir not found: {d}")

    keep = None
    if args.task_types:
        keep = tuple(t.strip() for t in args.task_types.split(",") if t.strip())

    train_games = collect_games(train_dir)
    val_games = collect_games(val_dir)
    if keep:
        train_games = [g for g in train_games if g[1].startswith(keep)]
        val_games = [g for g in val_games if g[1].startswith(keep)]
        print(f"[preprocess] task-type filter {keep}: {len(train_games)} train / {len(val_games)} val games")

    random.Random(args.seed).shuffle(train_games)
    random.Random(args.seed + 1).shuffle(val_games)

    train_rows = build_rows(
        train_games, args.train_split, limit=args.max_train, check_solvable=not args.no_solvable_check
    )
    val_rows = build_rows(val_games, args.val_split, limit=args.val_size, check_solvable=not args.no_solvable_check)

    train_path = os.path.join(args.out_dir, "alfworld_train.parquet")
    val_path = os.path.join(args.out_dir, "alfworld_val.parquet")
    pd.DataFrame(train_rows).to_parquet(train_path)
    pd.DataFrame(val_rows).to_parquet(val_path)

    print(f"[preprocess] wrote {len(train_rows)} train rows -> {train_path}")
    print(f"[preprocess] wrote {len(val_rows)} val rows   -> {val_path}")
    if train_rows:
        print("[preprocess] example row:")
        print(json.dumps(train_rows[0], indent=2, default=str)[:800])


if __name__ == "__main__":
    main()
