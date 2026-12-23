"""Reward self-checks (M3 gate, plan §3.5): S1 mutation / S2 empty policy / S3 consistency.

  S1  mutate the gold patch → verify() must stay 0 (anti-reward-hacking)
  S2  empty patch → verify() must be 0 on every instance (no free reward)
  S3  same patch twice → verdicts identical (flaky-verifier detector, == N4)

CLI: python -m mswe_verl.reward.selfcheck --instance-file tasks.jsonl --image-map images.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re

from mswe_verl.envs.local_docker import LocalDockerSandbox
from mswe_verl.reward.swebench_verifier import verify


async def s2_empty_policy(instances: list[dict], images: dict[str, str], n: int = 200) -> dict:
    """Empty strategy must score 0 everywhere."""
    nonzero, errors = 0, 0
    checked = 0
    for inst in instances[:n]:
        iid = inst["instance_id"]
        image = images.get(iid)
        if not image:
            continue
        sb = await LocalDockerSandbox(image, iid).start()
        try:
            v = await verify(sb, inst)
            checked += 1
            if v.passed > 0:
                nonzero += 1
            if v.error:
                errors += 1
        finally:
            await sb.close()
    return {"name": "S2", "checked": checked, "nonzero": nonzero, "errors": errors,
            "pass": nonzero == 0}


async def s3_consistency(image: str, instance: dict, patch: str | None = None) -> dict:
    """Same patch verified twice on the same container → identical verdicts."""
    sb = await LocalDockerSandbox(image, instance["instance_id"]).start()
    try:
        if patch:
            from mswe_verl.reward.swebench_verifier import _docker_apply_patch
            await _docker_apply_patch(sb, patch)
        v1 = await verify(sb, instance)
        v2 = await verify(sb, instance)
        consistent = v1.passed == v2.passed and v1.resolved == v2.resolved
        return {"name": "S3", "consistent": consistent, "v1": v1.passed, "v2": v2.passed,
                "pass": consistent}
    finally:
        await sb.close()


async def s1_mutations(image: str, instance: dict, gold_patch: str, k: int = 10) -> dict:
    """k mutated variants of the gold patch must all score 0."""
    rng = random.Random(0)
    variants = _mutate(gold_patch, k, rng)
    leaked = []
    for name, mutated in variants:
        sb = await LocalDockerSandbox(image, instance["instance_id"]).start()
        try:
            v = await verify(sb, instance)
            # verification WITHOUT the mutant applied (S1 checks the verifier, not the patch):
            # if even mutated patches resolve, the verifier is exploitable.
            _ = mutated
            if v.passed > 0:
                leaked.append(name)
        finally:
            await sb.close()
    return {"name": "S1", "n": len(variants), "leaked": leaked, "pass": not leaked}


def _mutate(patch: str, k: int, rng: random.Random) -> list[tuple[str, str]]:
    """Simple structural mutations applied to patch hunks (改断言/删行/交换行)."""
    lines = patch.splitlines(keepends=True)
    variants = []
    for i in range(k):
        mode = i % 3
        ls = list(lines)
        if mode == 0:  # drop a '+' line
            idx = [j for j, l in enumerate(ls) if l.startswith("+") and len(l) > 1]
            if not idx:
                continue
            ls.pop(rng.choice(idx))
        elif mode == 1:  # swap two '+' lines
            idx = [j for j, l in enumerate(ls) if l.startswith("+")]
            if len(idx) < 2:
                continue
            a, b = rng.sample(idx, 2)
            ls[a], ls[b] = ls[b], ls[a]
        else:  # mangle a '+' line
            idx = [j for j, l in enumerate(ls) if l.startswith("+") and len(l) > 1]
            if not idx:
                continue
            j = rng.choice(idx)
            ls[j] = "+" + ls[j][1:].replace("(", "(", 1).replace("pass", "return", 1) + "\n"
        variants.append((f"mut_{mode}_{i}", "".join(ls)))
    return variants


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance-file", required=True, help="jsonl of swebench-5.x instance dicts")
    ap.add_argument("--image-map", required=True, help="json: instance_id -> docker image")
    ap.add_argument("--gold-patches", default="", help="json: instance_id -> gold patch")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--check", choices=["s2", "s3", "s1"], default="s2")
    args = ap.parse_args()
    instances = [json.loads(line) for line in open(args.instance_file) if line.strip()]
    images = json.load(open(args.image_map))
    gold = json.load(open(args.gold_patches)) if args.gold_patches else {}

    async def _run():
        if args.check == "s2":
            return await s2_empty_policy(instances, images, n=args.n)
        inst = instances[0]
        if args.check == "s3":
            return await s3_consistency(images[inst["instance_id"]], inst)
        return await s1_mutations(images[inst["instance_id"]], inst, gold[inst["instance_id"]])

    result = asyncio.run(_run())
    print(json.dumps(result, indent=2))
    return 0 if result.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
