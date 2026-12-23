"""P0 E2E: reward 路径全链路验证(真实 smith 镜像)。

  A. gold patch 预置进容器 → verify → resolved=True (reward=1)
  B. 空 patch(不做任何修改)   → verify → resolved=False (reward=0)   [S2 单例]
  C. 同 patch 两次 verify       → verdicts 一致                          [S3/N4 单例]

Run: python tests/smoke_reward_e2e.py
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
from mswe_verl.reward.swebench_verifier import verify

TASKS = Path(__file__).resolve().parents[2] / "data" / "tasks.parquet"
INSTANCE_ID = "oauthlib__oauthlib.1fd52536.combine_file__09vlzwgc"


async def main() -> int:
    t = pd.read_parquet(TASKS)
    row = t[t.instance_id == INSTANCE_ID].iloc[0]
    instance = json.loads(row.spec_json)
    patch = instance.pop("_gold_patch", None)
    # gold patch from the raw dataset (spec_json doesn't carry it)
    raw = pd.read_parquet(TASKS.parent / "raw" / "d2_swe_smith.train.parquet")
    gold = raw[raw.instance_id == INSTANCE_ID].iloc[0]["patch"]
    image = row.image_name
    print(f"instance={INSTANCE_ID}\nimage={image}\ngold patch {len(gold)} chars")

    print("== A. gold solution (reverse-apply = bug fix) → resolved=True ==")
    sb = await LocalDockerSandbox(image, INSTANCE_ID).start()
    try:
        # SWE-smith semantics: dataset `patch` = bug-injection diff; a correct agent's
        # fix == reverse-apply. Simulate: restore bug state, reverse-apply as the agent would.
        import base64
        r = await sb.execute(
            f"cd /testbed && git config --global --add safe.directory /testbed && "
            f"git checkout -q {INSTANCE_ID} && "
            f"printf '%s' '{base64.b64encode(gold.encode()).decode()}' | base64 -d > /tmp/gold.diff && "
            "git apply -R --whitespace=nowarn /tmp/gold.diff", timeout_s=120)
        assert r.returncode == 0, r.output[:300]
        v1 = await verify(sb, instance)
        print(f"   resolved={v1.resolved} passed={v1.passed} report={ {k: v1.report.get(k) for k in list(v1.report)[:3]} }")
        assert v1.passed == 1.0, f"gold solution must resolve: {v1.error} {v1.report}"

        print("== C. consistency (same patch twice) ==")
        v2 = await verify(sb, instance)
        assert v1.passed == v2.passed, "verifier flaky (N4 violation)"
        print("   consistent ✓")
    finally:
        await sb.close()

    print("== B. empty policy → resolved=False ==")
    sb = await LocalDockerSandbox(image, INSTANCE_ID + "-empty").start()
    try:
        v3 = await verify(sb, instance)   # no patch applied
        print(f"   resolved={v3.resolved} passed={v3.passed}")
        assert v3.passed == 0.0, "empty policy must score 0 (S2 violation)"
    finally:
        await sb.close()

    print("REWARD_E2E_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
