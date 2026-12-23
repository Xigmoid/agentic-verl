"""Per-generation dev evaluation — mini 自带 runner 口径(零适配、同 harness).

Plan §3.8: dev = SBV 200 题固定子集 (avg@n, 贪心) + TB21(廉价版)。
两步:
  1. emit  (a) mini runner config = frozen.yaml 的四模板 + 冻结限制 + litellm→vLLM endpoint
           (b) dev 任务 HF dataset 目录(instance_id/problem_statement/image_name)
  2. run   `python -m minisweagent.run.benchmarks.swebench -c <mini config> --subset <dev dataset dir>`
  3. grade predictions.jsonl → mswe_verl.reward.swebench_verifier(同一验证器)→ resolved 率

Usage:
  python -m mswe_verl.eval.run_dev emit --endpoint http://127.0.0.1:8000/v1 \
      --model /sharedata/mdl/Qwen/Qwen3-4B-Instruct-2507 --out data/dev_run1
  # then (GPU window):
  bash data/dev_run1/run_mini.sh           # mini runner batch
  python -m mswe_verl.eval.run_dev grade --run-dir data/dev_run1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEV_SEED = 42
DEV_N_SBV = 200


def pick_sbv200() -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    ids = sorted(r["instance_id"] for r in ds)
    import random
    random.Random(DEV_SEED).shuffle(ids)
    return ids[:DEV_N_SBV]


def cmd_emit(args) -> int:
    from mswe_verl.protocol.constants import load_frozen
    frozen = load_frozen()
    out = Path(args.out)
    (out / "mini_config.yaml").write_text(
        "agent:\n"
        + yaml_block("system_template", frozen.templates["system_template"])
        + yaml_block("instance_template", frozen.templates["instance_template"])
        + f"  step_limit: {frozen.step_limit}\n  cost_limit: 0.\n"
        + "environment:\n  environment_class: docker\n  cwd: /testbed\n  timeout: 60\n"
        + "  env:\n"
        + "".join(f"    {k}: '{v}'\n" for k, v in frozen.exec_env.items())
        + "    BASH_ENV: /root/.bashrc\n"
        + "model:\n"
        + yaml_block("observation_template", frozen.templates["observation_template"])
        + yaml_block("format_error_template", frozen.templates["format_error_template"])
        + f"  model_name: openai/{args.model}\n"
        + f"  model_kwargs:\n    api_base: {args.endpoint}\n    temperature: 0.0\n    max_tokens: {frozen.per_turn_max_tokens}\n"
        + "    drop_params: true\n"
    )

    tasks = pd.read_parquet(args.tasks)
    if args.subset == "sbv200":
        ids = set(pick_sbv200())
        tasks = tasks[tasks.instance_id.isin(ids)]
    from datasets import Dataset
    ds = Dataset.from_pandas(tasks[["instance_id", "problem_statement", "image_name"]])
    ds.save_to_disk(str(out / "dev_tasks"))
    (out / "run_mini.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"DOCKER_HOST=${{DOCKER_HOST:-unix:///data/docker-sandbox/docker.sock}} \\\n"
        f"python -m minisweagent.run.benchmarks.swebench \\\n"
        f"  --subset {out / 'dev_tasks'} --split train --workers {args.workers} \\\n"
        f"  --config {out / 'mini_config.yaml'} -o {out / 'mini_out'}\n"
    )
    os.chmod(out / "run_mini.sh", 0o755)
    (out / "meta.json").write_text(json.dumps({"harness_config_sha256": frozen.sha256,
                                               "n_instances": len(ds), "subset": args.subset}, indent=2))
    print(f"emitted -> {out} ({len(ds)} instances)")
    return 0


def cmd_grade(args) -> int:
    """Grade mini_out/preds.json with the same verifier as training."""
    from mswe_verl.reward.swebench_verifier import _docker_run_eval_script  # noqa: F401
    run_dir = Path(args.run_dir)
    preds = json.loads((run_dir / "mini_out" / "preds.json").read_text())
    tasks = pd.read_parquet(args.tasks)
    spec_by_id = {r.instance_id: r.spec_json for _, r in tasks.iterrows()}
    image_by_id = {r.instance_id: r.image_name for _, r in tasks.iterrows()}

    from mswe_verl.envs.local_docker import LocalDockerSandbox
    resolved, total = 0, 0
    for iid, pred in preds.items():
        if iid not in spec_by_id or not spec_by_id[iid]:
            print(f"[skip] {iid}: no spec")
            continue
        instance = json.loads(spec_by_id[iid])
        instance.setdefault("image", image_by_id.get(iid))
        sb = _start_sync(image_by_id[iid], iid)
        try:
            _apply_patch_sync(sb, pred.get("model_patch") or "")
            # reuse async verify via asyncio.run
            import asyncio
            from mswe_verl.reward.swebench_verifier import verify
            v = asyncio.run(verify(sb, instance))
            total += 1
            resolved += int(v.resolved)
            print(f"{iid}: resolved={v.resolved}")
        finally:
            import asyncio
            asyncio.run(sb.close())
    print(f"RESOLVED {resolved}/{total}")
    (run_dir / "grade.json").write_text(json.dumps({"resolved": resolved, "total": total}))
    return 0


def _start_sync(image: str, instance_id: str):
    import asyncio
    return asyncio.run(LocalDockerSandbox(image, instance_id).start())


def _apply_patch_sync(sb, patch: str):
    import asyncio

    async def _apply():
        if not patch.strip():
            return True
        from mswe_verl.reward.swebench_verifier import _docker_apply_patch
        return await _docker_apply_patch(sb, patch)

    return asyncio.run(_apply())


def yaml_block(key: str, text: str) -> str:
    import yaml
    return yaml.safe_dump({key: text}, allow_unicode=True, default_flow_style=False, width=10_000)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("emit")
    p1.add_argument("--tasks", default=str(ROOT / "data" / "tasks.parquet"))
    p1.add_argument("--endpoint", required=True)
    p1.add_argument("--model", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--subset", default="sbv200", choices=["sbv200", "all"])
    p1.add_argument("--workers", type=int, default=8)
    p1.set_defaults(func=cmd_emit)

    p2 = sub.add_parser("grade")
    p2.add_argument("--run-dir", required=True)
    p2.add_argument("--tasks", default=str(ROOT / "data" / "tasks.parquet"))
    p2.set_defaults(func=cmd_grade)

    args = ap.parse_args()
    from mswe_verl.envs.local_docker import LocalDockerSandbox  # noqa: F401
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
