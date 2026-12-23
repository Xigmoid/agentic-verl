#!/usr/bin/env python
"""Generate one inspectable visual2code trajectory (real model, real env).

Produces a self-contained report directory:

    <out-dir>/
      reference.png          # 原始图片 (copy)
      instruction.txt        # 指令
      trajectory.json        # 完整轨迹 (conversation + per-round detail)
      report.md              # 人类可读报告: 轨迹 + 每步输出/渲染 + 评分
      render_round_N.png     # 每轮渲染结果快照
      code_round_N.py        # 每轮生成的代码

    python demo_trajectory.py --row 0 [--out-dir ...]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoProcessor, AutoTokenizer  # noqa: E402

from v2code_rl import config as v2cfg  # noqa: E402
from v2code_rl.agent_loop import Visual2CodeAgentLoop  # noqa: E402
from v2code_rl.prompts import extract_code  # noqa: E402
from test_agent_loop_online import OpenAICompatServerManager  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap  # noqa: E402
from verl.utils.dataset.rl_dataset import RLHFDataset  # noqa: E402

MODEL = os.environ.get("V2CODE_TEST_MODEL", "/sharedata/mdl/Qwen/Qwen3.5-4B")


async def run_episode(args):
    df = pd.read_parquet(args.parquet)
    row = df.iloc[args.row]
    raw_prompt = list(row["prompt"])
    extra_info = dict(row["extra_info"])
    ref = extra_info["ref_image"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ref, out_dir / "reference.png")
    (out_dir / "instruction.txt").write_text(extra_info["task"], encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    processor = AutoProcessor.from_pretrained(MODEL)
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 16384,
                    "response_length": 16384,
                    "multi_turn": {"max_assistant_turns": args.max_turns},
                }
            },
        }
    )
    loop = Visual2CodeAgentLoop(
        trainer_config=DictConfigWrap(config=cfg),
        server_manager=None,
        tokenizer=tokenizer,
        processor=processor,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config=OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})),
    )
    llm = OpenAICompatServerManager(loop, args.base_url, args.model)
    loop.server_manager = llm

    kwargs = {
        "raw_prompt": raw_prompt,
        "extra_info": extra_info,
        "index": args.row,
        "agent_name": "v2code_agent",
    }
    out = await loop.run({"temperature": args.temperature, "top_p": 1.0}, **kwargs)

    # ---- collect per-round artifacts ----
    work_dir = Path(out.extra_fields["work_dir"])
    rounds = []
    conv = loop.conversation
    assistant_turns = [i for i, m in enumerate(conv) if m["role"] == "assistant"]
    for r, ai in enumerate(assistant_turns, start=1):
        text = conv[ai]["content"]
        code = extract_code(text)
        obs = conv[ai + 1]["content"] if ai + 1 < len(conv) else None
        obs_text = ""
        if isinstance(obs, list):
            obs_text = next((it.get("text", "") for it in obs if it.get("type") == "text"), "")
        elif isinstance(obs, str):
            obs_text = obs
        snap = work_dir / f"render_round_{r}.py"
        snap_png = work_dir / f"render_round_{r}.png"
        entry = {
            "round": r,
            "assistant_output": text,
            "has_code": bool(code),
            "code": code,
            "observation": obs_text.strip(),
            "render_snapshot": str(snap_png) if snap_png.is_file() else None,
        }
        if code:
            (out_dir / f"code_round_{r}.py").write_text(code, encoding="utf-8")
        if snap_png.is_file():
            shutil.copyfile(snap_png, out_dir / f"render_round_{r}.png")
            entry["render_snapshot"] = str(out_dir / f"render_round_{r}.png")
        # per-round similarity vs reference (recomputed from the snapshot)
        if entry["render_snapshot"]:
            from v2code_rl.clip_reward import combined_similarity_sync

            entry["similarity"] = combined_similarity_sync(ref, entry["render_snapshot"])
        rounds.append(entry)

    sims = out.extra_fields.get("v2code_sims") or []
    trajectory = {
        "meta": {
            "model": args.model,
            "server": args.base_url,
            "temperature": args.temperature,
            "max_turns": args.max_turns,
            "backend": v2cfg.SIM_BACKEND,
            "weights": {"format": v2cfg.FORMAT_SCORE, "sim": v2cfg.CLIP_SCORE,
                        "emb_w": v2cfg.SIM_EMB_W, "ssim_w": v2cfg.SIM_SSIM_W,
                        "emb_floor": v2cfg.EMB_FLOOR},
        },
        "task": {
            "ref_image": str(ref),
            "instruction": extra_info["task"],
            "task_id": extra_info.get("task_id"),
        },
        "rounds": rounds,
        "result": {
            "reward_score": out.reward_score,
            "reward_breakdown": out.extra_fields["reward_breakdown"],
            "best_sim": out.extra_fields["v2code_best_sim"],
            "finish_reason": out.extra_fields["v2code_finish_reason"],
            "rounds": out.extra_fields["v2code_rounds"],
            "code_turns": out.extra_fields["v2code_code_turns"],
            "format_errors": out.extra_fields["v2code_format_errors"],
            "failed_rounds": out.extra_fields["v2code_failed_rounds"],
            "resp_tokens": len(out.response_ids),
            "trainable_tokens": sum(out.response_mask),
            "prompt_tokens": len(out.prompt_ids),
        },
        "conversation": loop.conversation,
    }
    (out_dir / "trajectory.json").write_text(
        json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- markdown report ----
    md = []
    md.append("# visual2code 轨迹检查报告\n")
    md.append(f"- **任务**: {extra_info.get('task_id')} (`{args.parquet}` row {args.row})")
    md.append(f"- **模型**: {args.model} @ {args.base_url}  |  temperature={args.temperature}")
    md.append(f"- **奖励**: `0.2*format + 0.8*(0.3*dino' + 0.7*ssim)`, dino floor={v2cfg.EMB_FLOOR}")
    md.append(f"\n## 原始图片与指令\n")
    md.append(f"![reference](reference.png)\n")
    md.append(f"> {extra_info['task']}\n")
    md.append(f"## 轨迹 ({len(rounds)} 轮, finish={out.extra_fields['v2code_finish_reason']})\n")
    for r in rounds:
        md.append(f"### Round {r['round']}\n")
        text = r["assistant_output"]
        md.append(f"**模型输出** ({len(text)} chars, code={'✓' if r['has_code'] else '✗'}):\n")
        md.append(f"```\n{text.strip()[:2000]}{' ...[截断]' if len(text) > 2000 else ''}\n```\n")
        if r["code"]:
            md.append(f"提取的代码见 [`code_round_{r['round']}.py`](code_round_{r['round']}.py)\n")
        md.append(f"**环境观察**:\n\n```\n{r['observation'][:800]}\n```\n")
        if r.get("similarity"):
            s = r["similarity"]
            md.append(
                f"**渲染结果** (emb={s['emb_rescaled']:.4f}, ssim={s['ssim']:.4f}, "
                f"**sim={s['sim']:.4f}**):\n\n"
                f"![render_round_{r['round']}](render_round_{r['round']}.png)\n"
            )
        elif r["has_code"]:
            md.append("**渲染结果**: 本轮执行失败, 无图片\n")
        md.append("\n---\n")
    res = trajectory["result"]
    bd = res["reward_breakdown"]
    md.append("## 最终评分\n")
    md.append(f"| 分项 | 值 |")
    md.append(f"|---|---|")
    md.append(f"| format ({res['code_turns']} code turns / {res['format_errors']} errors) | {bd['format']:.4f} |")
    if res["best_sim"]:
        bs = res["best_sim"]
        md.append(f"| emb (DINOv2, raw {bs['emb_raw']:.4f} → rescaled) | {bs['emb_rescaled']:.4f} |")
        md.append(f"| ssim | {bs['ssim']:.4f} |")
        md.append(f"| sim = 0.3*emb + 0.7*ssim | {bs['sim']:.4f} |")
    md.append(f"| **sim 部分 (×0.8)** | **{bd['sim']:.4f}** |")
    md.append(f"| **总奖励** | **{bd['total']:.4f}** |")
    md.append(f"\n- finish: `{res['finish_reason']}`, rounds={res['rounds']}, "
              f"resp_tokens={res['resp_tokens']} (trainable {res['trainable_tokens']}), "
              f"prompt_tokens={res['prompt_tokens']}")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\n[demo] 报告: {out_dir/'report.md'}")
    print(f"[demo] 轨迹: {out_dir/'trajectory.json'}")
    print(f"[demo] reward={out.reward_score:.4f} breakdown={json.dumps(bd)}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("V2CODE_TEST_BASE_URL", "http://172.16.0.100:8999/v1"))
    ap.add_argument("--model", default="qwen35-4b")
    ap.add_argument("--parquet", default=str(Path(__file__).parent / "data" / "v2code_val_pool.parquet"))
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "outputs" / "demo_trajectory"))
    args = ap.parse_args()
    asyncio.run(run_episode(args))
