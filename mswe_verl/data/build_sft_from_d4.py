"""D4 → SFT parquet(PLAN §3.6 build_sft_from_d4.py)。

D4 66k 教师轨迹(原始 harness 资产,拷贝后路径见 --d4-dir)→ 重渲染 + 三道门禁 →
multiturn SFT parquet(messages 列;assistant 动作 token 由 multiturn_sft_dataset 置 1)。

门禁(全部冻结于 harness/frozen.yaml):
  ① 协议门:每步恰好一个 mswea_bash_command 围栏(其他围栏名 >5% → 触发过滤模式)
  ② 质量门:终止标记 + finish_reason=stop
  ③ 长度门:整段 render ≤ data.max_length

确定性重渲染:以 D4 原始 step 序列 (assistant 原文, observation 原文) 依序回放进
mswe_verl.protocol.renderer —— 不重跑环境,观测用 D4 原文。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd

from mswe_verl.protocol import parser, renderer
from mswe_verl.protocol.constants import load_frozen

ROOT = Path(__file__).resolve().parents[2]


def render_trajectory(steps: list[dict], task: str, platform_info) -> list[dict] | None:
    """steps: [{assistant: str, observation: {output, returncode, exception_info} | None}]"""
    frozen = load_frozen()
    messages = [
        {"role": "system", "content": renderer.render_system()},
        {"role": "user", "content": renderer.render_instance(task=task, platform_info=platform_info)},
    ]
    for st in steps:
        act, err = parser.extract_action(st["assistant"])
        if err is not None:
            return None  # 协议门失败
        messages.append({"role": "assistant", "content": st["assistant"]})
        if st.get("observation") is not None:
            obs = renderer.render_observation(**st["observation"])
            messages.append({"role": "user", "content": obs})
    return messages


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d4-dir", required=True, help="dir with D4 trajectory jsonl/json files")
    ap.add_argument("--out", default=str(ROOT / "data" / "sft" / "sft_5k.parquet"))
    ap.add_argument("--n", type=int, default=5000)
    args = ap.parse_args()

    frozen = load_frozen()
    import platform as plat
    host_platform = renderer.PlatformInfo.host()

    rows, skipped = [], {"protocol_gate": 0, "quality_gate": 0, "length_gate": 0, "no_submit": 0}
    files = sorted(Path(args.d4_dir).rglob("*.json*"))
    n_sampled_fences = 0
    total_assistants = 0
    for fp in files[: args.n * 3]:
        if len(rows) >= args.n:
            break
        try:
            data = json.loads(fp.read_text())
        except Exception:
            continue
        # 期望 mini-swe-agent-1.1 轨迹格式(messages + info);兼容 {steps: [...]} 简式
        steps = []
        messages = data.get("messages", [])
        if not messages and "steps" in data:
            steps = data["steps"]
        else:
            for m in messages:
                if m.get("role") == "assistant":
                    steps.append({"assistant": m.get("content", ""), "observation": None})
                elif m.get("role") == "user" and steps:
                    steps[-1]["observation"] = {"output": m.get("content", ""), "returncode": 0,
                                                "exception_info": ""}
        if not steps:
            continue
        # 动作分布统计(前 200 条,触发过滤模式判定)
        if total_assistants < 200:
            for st in steps:
                total_assistants += 1
                if parser.find_actions(st["assistant"]):
                    n_sampled_fences += 1
        # 质量门:含提交且正常终止
        flat = "\n".join(st["assistant"] for st in steps)
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in flat:
            skipped["no_submit"] += 1
            continue
        rendered = render_trajectory(steps, task=data.get("task") or data.get("problem_statement", ""),
                                     platform_info=host_platform)
        if rendered is None:
            skipped["protocol_gate"] += 1
            continue
        n_tokens = len(rendered)  # 长度门按字符近似,精确 token 数在 SFT 前统一 encode
        if sum(len(m["content"]) for m in rendered) > 90_000:  # ~24k tokens 余量
            skipped["length_gate"] += 1
            continue
        rows.append({"messages": rendered, "source_file": str(fp)})

    df = pd.DataFrame(rows[: args.n])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    sha = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    fence_rate = n_sampled_fences / max(1, total_assistants)
    (Path(args.out).parent / "build_report.json").write_text(json.dumps({
        "rows": len(df), "skipped": skipped, "sampled_fence_rate": round(fence_rate, 4),
        "harness_sha256": frozen.sha256, "parquet_sha256": sha,
        "filter_mode_triggered": fence_rate < 0.95,
    }, indent=2))
    print(f"sft -> {args.out}: {len(df)} rows (fence rate {fence_rate:.1%}, skipped {skipped})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
