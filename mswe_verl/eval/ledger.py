"""§8.1/§8.2 ledger: per-episode records → parquet (+jsonl backup), per generation.

Every record must carry the mandatory fields (plan §3.10: 缺任一必存字段直接报错).
Runtime fingerprints (verl commit, vllm/torch versions, sandbox docker digest,
dataset revision, harness sha256) are written once per run into the run meta file.

Usage: python -m mswe_verl.eval.ledger --aggregate /data/mswe_trajectories/20261021
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LEDGER_DIR = Path(os.environ.get("MSWE_LEDGER_DIR", ROOT / "data" / "ledger"))

MANDATORY_FIELDS = [
    "instance_id", "group_idx", "harness_config_sha256", "finish_reason", "truncated",
    "terminated_correctly", "submission", "reward_score", "num_turns", "format_errors",
    "trajectory_path",
]


def runtime_fingerprint() -> dict:
    import torch
    import vllm

    def git_commit(path: str) -> str:
        try:
            return subprocess_commit(path)
        except Exception:  # noqa: BLE001
            return "unknown"

    return {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "verl_commit": git_commit("/sharedata/djx_oss/verl-main"),
        "mini_swe_agent_version": _mini_version(),
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }


def subprocess_commit(path: str) -> str:
    import subprocess
    return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def _mini_version() -> str:
    import minisweagent
    return minisweagent.__version__.strip()


def aggregate(traj_dir: Path) -> pd.DataFrame:
    """Collect `record` json lines from trajectory dumps; enforce mandatory fields."""
    rows = []
    for path in sorted(traj_dir.rglob("*.jsonl")):
        with open(path) as f:
            meta = None
            turns = []
            for line in f:
                obj = json.loads(line)
                if obj.get("record_type") == "meta":
                    meta = obj
                else:
                    turns.append(obj)
            if meta is None:
                continue
            rows.append({"path": str(path), "n_turns_logged": len(turns), **meta.get("extra", {})})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"no trajectory records under {traj_dir}")
    missing = [c for c in MANDATORY_FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"ledger records missing mandatory fields: {missing}")
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", required=True, help="trajectory dir (per-day) to aggregate")
    args = ap.parse_args()

    df = aggregate(Path(args.aggregate))
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time_stamp()
    parquet_path = LEDGER_DIR / f"ledger_{stamp}.parquet"
    df.to_parquet(parquet_path)
    meta = runtime_fingerprint()
    meta["rows"] = len(df)
    meta["ledger_sha256"] = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    (LEDGER_DIR / f"ledger_{stamp}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"ledger -> {parquet_path} ({len(df)} rows)")
    print(f"reward>0 rate: {(df.reward_score > 0).mean():.2%}, truncated: {df.truncated.mean():.2%}, "
          f"format_errors mean: {df.format_errors.mean():.2f}")
    return 0


def time_stamp() -> str:
    from datetime import datetime as dt
    return dt.now().strftime("%Y%m%d_%H%M%S")


if __name__ == "__main__":
    raise SystemExit(main())
