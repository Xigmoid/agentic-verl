#!/usr/bin/env python
"""Standalone smoke test for the ALFWorld env layer (no GPU / no verl needed).

    python smoke_test.py --games 8 --steps 5
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from alfworld_rl.env_pool import get_pool  # noqa: E402
from alfworld_rl.prompts import parse_action  # noqa: E402

DEFAULT_DATA_ROOT = os.environ.get(
    "ALFWORLD_DATA_ROOT", "/sharedata/djx_oss/data/alfworld-data/json_2.1.1"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    games = sorted(glob.glob(os.path.join(args.data_root, "train", "*", "*", "game.tw-pddl")))
    random.Random(0).shuffle(games)
    games = games[: args.games]
    assert games, f"no games found under {args.data_root}"

    async def play(game_file: str) -> dict:
        pool = get_pool()
        env = await pool.acquire(game_file)
        try:
            t0 = time.time()
            res = await pool.reset(env)
            obs = res.obs
            assert "Your task is to:" in obs, obs
            n_valid = 0
            for _ in range(args.steps):
                # pick a random admissible command, format it like the model would
                action = random.choice(res.admissible_commands)
                reply = f"Thought: I should try something.\nAct: {action}"
                parsed, err = parse_action(reply)
                assert parsed == action, (parsed, err, action)
                res = await pool.step(env, parsed)
                obs = res.obs
                n_valid += 1
            return {
                "game": os.path.basename(os.path.dirname(os.path.dirname(game_file))),
                "secs": round(time.time() - t0, 2),
                "steps": n_valid,
                "won": res.won,
            }
        finally:
            await pool.release(env)

    async def main_async() -> None:
        t0 = time.time()
        results = await asyncio.gather(*[play(g) for g in games])
        dt = time.time() - t0
        for r in results:
            print(r)
        print(f"[smoke] {len(results)} episodes in {dt:.2f}s ({dt / len(results):.2f}s/episode)")

    asyncio.run(main_async())


if __name__ == "__main__":
    main()
