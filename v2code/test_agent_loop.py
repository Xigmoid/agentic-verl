#!/usr/bin/env python
"""Offline test of Visual2CodeAgentLoop with a scripted (fake) LLM.

Validates the loop mechanics without a vLLM server (uses the real Qwen3.5
processor for the multimodal path and the real CLIP reward model):

  - token accounting: prompt + response = full conversation
  - response_mask: 1 on assistant tokens (think+code), 0 on observations
  - reference image in the prompt -> multi_modal_data carries it
  - rendered image fed back -> appended to multi_modal_data in order
  - code execution + render collection (matplotlib Agg, output.png)
  - reward = format + CLIP similarity (real CLIP on CPU)
  - final-answer turn (no code block) ends the episode

    python test_agent_loop.py
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omegaconf import OmegaConf  # noqa: E402

from transformers import AutoProcessor, AutoTokenizer  # noqa: E402

from v2code_rl import config as v2cfg  # noqa: E402
from v2code_rl.agent_loop import Visual2CodeAgentLoop  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap  # noqa: E402
from verl.utils.dataset.rl_dataset import RLHFDataset  # noqa: E402

MODEL = os.environ.get("V2CODE_TEST_MODEL", "/sharedata/mdl/Qwen/Qwen3.5-4B")

GOOD_CODE = '''```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
cats = ["A", "B", "C", "D"]
vals = [3, 7, 2, 5]
ax.bar(cats, vals, color="steelblue")
ax.set_title("Demo Bar Chart")
ax.set_xlabel("category")
ax.set_ylabel("value")
plt.savefig("output.png", dpi=150, bbox_inches="tight")
```'''

FINAL_ANSWER = "渲染结果与参考图一致，任务完成。"


def make_reference(work_dir: Path) -> Path:
    """Render the 'ground truth' chart with the very same code -> CLIP sim ~1."""
    code = GOOD_CODE.split("```python\n")[1].split("```")[0]
    ref_dir = work_dir / "ref_src"
    ref_dir.mkdir(parents=True, exist_ok=True)
    import subprocess

    subprocess.run(
        [sys.executable, "-c", code], cwd=str(ref_dir), check=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    ref = work_dir / "reference.png"
    (ref_dir / "output.png").replace(ref)
    return ref


class ScriptedLLM:
    """Round 1: full code block; round 2: final answer (no code)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = 0

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        self.calls += 1
        reply = GOOD_CODE if self.calls == 1 else FINAL_ANSWER
        ids = self.tokenizer.encode(reply, add_special_tokens=False)
        return type("T", (), {"token_ids": ids, "log_probs": None})()


async def main(feedback_image: bool):
    work_dir = Path(tempfile.mkdtemp(prefix="v2code_test_"))
    ref = make_reference(work_dir)
    print(f"[test] reference image: {ref}")

    v2cfg.FEEDBACK_IMAGE = feedback_image
    v2cfg.SHOW_CLIP_IN_OBS = True
    v2cfg.FORMAT_SCORE = 0.2
    v2cfg.CLIP_SCORE = 0.8

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    processor = AutoProcessor.from_pretrained(MODEL)

    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 4096,
                    "response_length": 8192,
                    "multi_turn": {"max_assistant_turns": 4},
                }
            },
        }
    )
    data_cfg = OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})

    loop = Visual2CodeAgentLoop(
        trainer_config=DictConfigWrap(config=cfg),
        server_manager=None,
        tokenizer=tokenizer,
        processor=processor,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config=data_cfg),
    )
    llm = ScriptedLLM(tokenizer)
    loop.server_manager = llm

    raw_prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{ref}"},
                {"type": "text", "text": "请复现这张图：一个柱状图，标题 Demo Bar Chart。"},
            ],
        }
    ]
    kwargs = {
        "raw_prompt": raw_prompt,
        "extra_info": {"ref_image": str(ref), "task": "复现柱状图", "index": 0},
        "index": 0,
        "agent_name": "v2code_agent",
    }
    out = await loop.run({"temperature": 1.0}, **kwargs)

    # ---- invariants ------------------------------------------------------
    assert out.reward_score is not None, "reward_score must always be set"
    assert len(out.response_ids) == len(out.response_mask) > 0
    assert len(out.prompt_ids) <= 4096 and len(out.response_ids) <= 8192

    resp_text = tokenizer.decode(out.response_ids, skip_special_tokens=True)
    assert "matplotlib" in resp_text, "assistant code must be in the trained response"
    assert sum(out.response_mask) > 0, "assistant tokens must be trainable"
    # observation tokens are mask 0
    obs_frac = 1 - sum(out.response_mask) / len(out.response_mask)
    assert obs_frac > 0, "observation tokens must exist with mask 0"

    mm = out.multi_modal_data or {}
    imgs = mm.get("images") or []
    if feedback_image:
        assert len(imgs) == 2, f"ref + fed-back render expected, got {len(imgs)}"
        assert out.extra_fields["v2code_rounds_with_render"] == 1
    else:
        assert len(imgs) == 1, f"only the reference image expected, got {len(imgs)}"

    bd = out.extra_fields["reward_breakdown"]
    assert bd["format"] == v2cfg.FORMAT_SCORE, f"format part: {bd}"
    assert bd["sim"] > 0.5 * v2cfg.CLIP_SCORE, (
        f"similarity of identical renders should be high: {bd}"
    )
    assert abs(out.reward_score - bd["total"]) < 1e-6
    assert out.extra_fields["v2code_finish_reason"] == "final_answer"
    assert llm.calls == 2

    best = out.extra_fields["v2code_best_sim"]
    assert best["ssim"] > 0.9 and best["emb_rescaled"] > 0.9, best

    print(
        f"[test] rounds={out.num_turns} resp_tokens={len(out.response_ids)} "
        f"trainable={sum(out.response_mask)} obs_frac={obs_frac:.2f}"
    )
    print(f"[test] sim={best['sim']:.4f} (emb={best['emb_rescaled']:.4f} ssim={best['ssim']:.4f})")
    print(f"[test] reward={out.reward_score:.4f} breakdown={bd}")
    print(f"[test] finish={out.extra_fields['v2code_finish_reason']} images={len(imgs)}")
    print(f"[test] work_dir={out.extra_fields['work_dir']}")
    print("[test] Visual2CodeAgentLoop OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-feedback-image", action="store_true")
    args = ap.parse_args()
    asyncio.run(main(feedback_image=not args.no_feedback_image))
