"""Evaluate the RL-trained v2code model on N validation cases.

Greedy decoding (temperature 0, matching verl's val protocol), 3 ReAct turns,
same reward as training (last-success round similarity).  Runs the real
agent loop against a local vLLM OpenAI endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))


async def main(args):
    import pandas as pd
    import aiohttp
    from omegaconf import OmegaConf
    from transformers import AutoProcessor, AutoTokenizer

    from verl.utils.dataset.rl_dataset import RLHFDataset
    from v2code_rl.agent_loop import Visual2CodeAgentLoop
    from test_agent_loop_online import DictConfigWrap, OpenAICompatServerManager

    df = pd.read_parquet(args.parquet)
    tokenizer = AutoTokenizer.from_pretrained(MODEL := args.model)
    processor = AutoProcessor.from_pretrained(args.model)

    cfg = OmegaConf.create({
        "actor_rollout_ref": {"rollout": {
            "prompt_length": 16384,
            "response_length": 16384,
            "multi_turn": {"max_assistant_turns": args.max_turns},
        }},
    })
    data_cfg = OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})

    results = []
    for row_idx in args.rows:
        row = df.iloc[row_idx]
        raw_prompt = list(row["prompt"])
        extra_info = dict(row["extra_info"])
        ref = extra_info["ref_image"]
        print(f"\n===== case {row_idx}: {Path(ref).name} ({extra_info['task'][:40]}...)")

        loop = Visual2CodeAgentLoop(
            trainer_config=DictConfigWrap(config=cfg),
            server_manager=None,
            tokenizer=tokenizer,
            processor=processor,
            dataset_cls=RLHFDataset,
            data_config=DictConfigWrap(config=data_cfg),
        )
        llm = OpenAICompatServerManager(loop, args.base_url, args.model_name)
        loop.server_manager = llm
        out = await loop.run(
            {"temperature": 0.0, "top_p": 1.0},
            raw_prompt=raw_prompt,
            extra_info=extra_info,
            index=row_idx,
            agent_name="v2code_agent",
        )
        bd = out.extra_fields["reward_breakdown"]
        sims = out.extra_fields.get("v2code_sims") or []
        last = out.extra_fields.get("v2code_last_sim")
        rec = {
            "case": row_idx,
            "ref": Path(ref).name,
            "ref_path": ref,
            "reward": round(out.reward_score, 4),
            "format": round(bd["format"], 3),
            "sim": round(bd["sim"], 4),
            "emb": round(sims[-1]["emb_rescaled"], 3) if sims else None,
            "ssim": round(sims[-1]["ssim"], 3) if sims else None,
            "rounds": out.extra_fields["v2code_rounds"],
            "code_turns": out.extra_fields["v2code_code_turns"],
            "failed_rounds": out.extra_fields["v2code_failed_rounds"],
            "finish": out.extra_fields["v2code_finish_reason"],
            "work_dir": out.extra_fields["work_dir"],
        }
        print(f"  reward={rec['reward']} sim={rec['sim']} (emb {rec['emb']} ssim {rec['ssim']}) "
              f"rounds={rec['rounds']} code={rec['code_turns']} fail={rec['failed_rounds']} finish={rec['finish']}")
        results.append(rec)

    import numpy as np

    # 保存参考图与模型渲染图到 outputs/val
    val_dir = Path(__file__).parent / "outputs" / "val"
    val_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        case_dir = Path(r["work_dir"])
        import shutil

        shutil.copyfile(r["ref_path"], val_dir / f"case{r['case']:02d}_reference.png")
        renders = sorted(case_dir.glob("render_round_*.png"))
        if renders:
            shutil.copyfile(renders[-1], val_dir / f"case{r['case']:02d}_render.png")

    rews = [r["reward"] for r in results]
    sims = [r["sim"] for r in results if r["sim"] is not None]
    zero = sum(1 for r in results if r["reward"] == 0)
    print(f"\n===== summary over {len(results)} cases")
    print(f"reward: mean={sum(rews)/len(rews):.4f} max={max(rews):.4f} "
          f"zero_reward_cases={zero}")
    if sims:
        print(f"sim(last success): mean={sum(sims)/len(sims):.4f} max={max(sims):.4f}")
    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("saved:", out_path)


if __name__ == "__main__":
    import asyncio

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/v2code_val_pool.parquet")
    ap.add_argument("--rows", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--model", default="/sharedata/djx_oss/agentic_rl/checkpoints/rl/v2code-qwen35-4b-merged-step100")
    ap.add_argument("--model-name", default="qwen35-4b-rl100")
    ap.add_argument("--base-url", default="http://127.0.0.1:8999/v1")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--out", default="outputs/rl_logs/eval_step100_10cases.json")
    asyncio.run(main(ap.parse_args()))
