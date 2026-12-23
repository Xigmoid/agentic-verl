"""D6: unify D1/D2/D3 raw dumps → GRPO task parquet (plan §3.6).

Output schema (one row per task instance):
  data_source        d1_swe_gym | d2_swe_smith | d3_swe_rebench
  instance_id
  repo, base_commit, version
  problem_statement  (truncated by --max-problem-chars gate)
  image_name         via instance field or swebench naming convention
  spec_json          swebench-5.x instance shape for the verifier (eval_script etc.)
  agent_name         "mini_swe_agent"
  raw_prompt         placeholder messages list (host platform); loop re-renders with
                     the sandbox probed platform (recorded in ledger)

Usage: python -m mswe_verl.data.build_tasks --raw-dir data/raw --out data/tasks.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BLACKLIST_REPOS = {  # 12 SBV repos (plan §3.6 contamination)
    "django/django", "sympy/sympy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "astropy/astropy", "pytest-dev/pytest", "mwaskom/seaborn", "pydata/xarray",
    "pvlib/pvlib-python", "pydicom/pydicom", "sphinx-doc/sphinx", "requests/requests",
}


def docker_image_for(instance: dict, dataset: str) -> str:
    # 1) explicit fields win (mini swebench.py get_swebench_docker_image_name parity)
    for key in ("image_name", "docker_image", "image"):
        if instance.get(key):
            return str(instance[key])
    iid = instance["instance_id"]
    id_docker = iid.replace("__", "_1776_")
    return f"docker.io/swebench/sweb.eval.x86_64.{id_docker}:latest".lower()


def synthesize_eval_script(instance: dict, dataset: str) -> str | None:
    """Datasets without a shipped eval_script (SWE-smith, SWE-rebench): synthesize a
    pytest script in swebench convention. Model patch is applied BEFORE the script
    (by the verifier); the bug-activation/reset lives in `reset_cmd` (spec payload),
    because SWE-smith images carry one git branch per task instance:
    `main` (clean) + `<instance_id>` (Bug Patch → F2P tests removed)."""
    if dataset not in ("d2_swe_smith", "d3_swe_rebench"):
        return None
    f2p = instance.get("FAIL_TO_PASS") or []
    p2p = instance.get("PASS_TO_PASS") or []
    f2p = json.loads(f2p) if isinstance(f2p, str) else f2p
    p2p = json.loads(p2p) if isinstance(p2p, str) else p2p
    tests = sorted(set(list(f2p) + list(p2p)))
    if not tests:
        return None
    directives = " ".join(f'"{t}"' for t in tests)
    return (
        "#!/bin/bash\n"
        "set -uo pipefail\n"
        "source /opt/miniconda3/bin/activate\n"
        "conda activate testbed\n"
        "git config --global --add safe.directory /testbed\n"
        "cd /testbed\n"
        'echo ">>>>> Start Test Output"\n'
        f"python -m pytest {directives} -rA --tb=no -p no:cacheprovider -p no:randomly\n"
        "echo SWEBENCH_TEST_EXIT: $?\n"
        'echo ">>>>> End Test Output"\n'
    )


def _reset_cmd(instance: dict, dataset: str) -> str:
    """Bug-state restore executed by the verifier BEFORE applying the agent patch."""
    if dataset == "d2_swe_smith":
        iid = instance["instance_id"]
        # branch tip = buggy tree (F2P tests deleted); restore test files from main
        return f"git reset --hard origin/{iid} && git clean -fdq && git checkout main -- tests/"
    base = instance.get("base_commit", "")
    hard = f"git reset --hard {base}" if base else "git reset --hard"
    return f"{hard} && git clean -fdq"


def _log_parser(instance: dict, dataset: str) -> str:
    ic = instance.get("install_config") or {}
    if isinstance(ic, dict) and ic.get("log_parser"):
        return ic["log_parser"]
    return "parse_log_pytest"


def build_spec_json(instance: dict, dataset: str) -> str | None:
    """swebench-5.x verifier needs: instance_id, image, repo, version, FAIL_TO_PASS,
    PASS_TO_PASS, log_parser, eval_type, eval_script. Shipped eval_script preferred;
    synthesized for datasets that lack it; anything else → None (visible as missing,
    never guessed — plan §3.5)."""
    row = dict(instance)
    row.setdefault("image", instance.get("image_name") or instance.get("docker_image"))
    eval_script = row.get("eval_script") or synthesize_eval_script(row, dataset)
    required = ["instance_id", "image", "FAIL_TO_PASS", "PASS_TO_PASS"]
    missing = [k for k in required if not row.get(k)]
    if missing or not eval_script:
        return None
    return json.dumps({
        "instance_id": row["instance_id"],
        "image": row["image"],
        "repo": row.get("repo", ""),
        "version": row.get("version", ""),
        "FAIL_TO_PASS": row["FAIL_TO_PASS"],
        "PASS_TO_PASS": row["PASS_TO_PASS"],
        "log_parser": row.get("log_parser") or _log_parser(row, dataset),
        "eval_type": row.get("eval_type") or "fail_only",
        "eval_script": eval_script,
        "base_commit": row.get("base_commit", ""),
        "reset_cmd": _reset_cmd(row, dataset),
        "test_patch": row.get("test_patch", ""),
    }, ensure_ascii=False)


def normalize_dataset(name: str, records: list[dict], split: str = "train") -> pd.DataFrame:
    rows = []
    for inst in records:
        if inst.get("repo") in BLACKLIST_REPOS:
            continue
        image = docker_image_for(inst, name)
        spec_json = build_spec_json(inst, name)
        rows.append({
            "data_source": name,
            "instance_id": inst.get("instance_id"),
            "repo": inst.get("repo"),
            "base_commit": inst.get("base_commit", ""),
            "version": inst.get("version", ""),
            "problem_statement": inst.get("problem_statement", "") or inst.get("task", ""),
            "image_name": image,
            "spec_json": spec_json,
            "agent_name": "mini_swe_agent",
            "split": split,
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "tasks.parquet"))
    args = ap.parse_args()

    frames = []
    for part in sorted(Path(args.raw_dir).glob("*.parquet")):
        stem = part.stem                       # e.g. d2_swe_smith.train
        name = stem.split(".")[0]              # d2_swe_smith
        split = stem.split(".")[1] if "." in stem else "train"
        import pyarrow.parquet as pq
        records = pq.read_table(part).to_pylist()   # list cols are JSON strings now
        uni = normalize_dataset(name, records, split)
        frames.append(uni)
        print(f"{part.name}: {len(records)} -> {len(uni)} (after repo blacklist)")
    if not frames:
        print("no raw parquet found; run pull_datasets.py first")
        return 1
    tasks = pd.concat(frames, ignore_index=True)
    tasks = tasks.dropna(subset=["instance_id"]).drop_duplicates(subset=["data_source", "instance_id"])
    tasks.to_parquet(args.out)
    sha = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    print(f"tasks -> {args.out}: {len(tasks)} rows, sha256={sha[:16]}...")
    print(f"spec_json coverage: {(tasks.spec_json.notna()).mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
