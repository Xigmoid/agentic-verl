"""P0b E2E: rebench 验证流(常规 SWE-bench 形态,base_commit reset)。

rebench 镜像:repo 在 base_commit、F2P 处于 fail 状态;agent patch 正向 apply 修复。
dataset `patch` = gold fix(正向)。

Run: python tests/smoke_reward_e2e_rebench.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("DOCKER_HOST", "unix:///data/docker-sandbox/docker.sock")

import pandas as pd

from mswe_verl.envs.local_docker import LocalDockerSandbox
from mswe_verl.reward.swebench_verifier import _docker_apply_patch, verify

TASKS = Path(__file__).resolve().parents[2] / "data" / "tasks.parquet"
INSTANCE_ID = "0b01001001__spectree-64"
RAW = "data/raw/d3_swe_rebench.filtered.parquet"


async def main() -> int:
    t = pd.read_parquet(TASKS)
    row = t[t.instance_id == INSTANCE_ID].iloc[0]
    instance = json.loads(row.spec_json)
    raw = pd.read_parquet(Path(__file__).resolve().parents[2] / RAW)
    gold = raw[raw.instance_id == INSTANCE_ID].iloc[0]["patch"]
    print(f"instance={INSTANCE_ID} image={row.image_name} gold {len(gold)} chars")

    print("== A. pristine → resolved=False (bug present) ==")
    sb = await LocalDockerSandbox(row.image_name, INSTANCE_ID + "-empty").start()
    try:
        v0 = await verify(sb, instance)
        print(f"   resolved={v0.resolved} passed={v0.passed}")
        assert v0.passed == 0.0, "pristine must fail (F2P red)"
    finally:
        await sb.close()

    print("== B. gold patch → resolved=True ==")
    sb = await LocalDockerSandbox(row.image_name, INSTANCE_ID).start()
    try:
        # simulate agent work: apply gold fix as its working-tree change
        ok = await _docker_apply_patch(sb, gold)
        assert ok, "gold patch failed to apply"
        v1 = await verify(sb, instance)
        print(f"   resolved={v1.resolved} passed={v1.passed}")
        assert v1.passed == 1.0, f"gold must resolve: {v1.error}"

        print("== C. consistency ==")
        v2 = await verify(sb, instance)
        assert v1.passed == v2.passed, "N4 violation"
        print("   consistent ✓")
    finally:
        await sb.close()

    print("REBENCH_E2E_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
