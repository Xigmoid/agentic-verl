#!/usr/bin/env python
"""Online smoke test of Visual2CodeAgentLoop against a real vLLM server.

Deploys/runs a temporary OpenAI-compatible vLLM server (e.g. the temporary
service on 172.16.0.100:8999, image lazymio/vllm-backport:v0.13.0-sm80 with
Qwen3.5-4B) and drives the REAL loop end to end:

  real reference image -> model writes matplotlib code -> sandboxed execution
  -> rendered image fed back -> CLIP reward computed for real.

The ``server_manager`` is an adapter over ``/v1/chat/completions`` that
replays ``loop.conversation`` (the loop still believes it is talking token
ids to verl's LLMServerManager).  This exercises the full loop logic; only
exact token identity with verl's server is out of scope.

    python test_agent_loop_online.py --base-url http://172.16.0.100:8999/v1
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import aiohttp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoProcessor, AutoTokenizer  # noqa: E402

from v2code_rl.agent_loop import Visual2CodeAgentLoop  # noqa: E402
from v2code_rl.prompts import strip_think  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap  # noqa: E402
from verl.utils.dataset.rl_dataset import RLHFDataset  # noqa: E402

MODEL = os.environ.get("V2CODE_TEST_MODEL", "/sharedata/mdl/Qwen/Qwen3.5-4B")


class OpenAICompatServerManager:
    """Test double: replay loop.conversation through /v1/chat/completions."""

    def __init__(self, loop, base_url: str, model: str):
        self.loop = loop
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.calls = 0

    @staticmethod
    def _to_openai_content(content):
        if isinstance(content, str):
            return content
        items = []
        for it in content:
            if it.get("type") == "image":
                path = str(it["image"]).replace("file://", "")
                with open(path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
                items.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            else:
                items.append({"type": "text", "text": str(it.get("text", ""))})
        return items

    def _build_messages(self):
        msgs = []
        for m in self.loop.conversation:
            content = self._to_openai_content(m["content"])
            if m["role"] == "assistant":
                # strip think blocks so the chat template re-render stays clean
                content = strip_think(content if isinstance(content, str) else "").strip()
            msgs.append({"role": m["role"], "content": content})
        # drop trailing assistant history beyond the latest user turn (the
        # server regenerates it); the loop calls generate *before* appending
        return msgs

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        self.calls += 1
        body = {
            "model": self.model,
            "messages": self._build_messages(),
            "temperature": sampling_params.get("temperature", 1.0),
            "top_p": sampling_params.get("top_p", 1.0),
            "max_tokens": sampling_params.get("max_tokens", 2048),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        timeout = aiohttp.ClientTimeout(total=600)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers={"Authorization": "Bearer EMPTY"},
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        n_prompt = data.get("usage", {}).get("prompt_tokens", -1)
        print(f"[llm] call#{self.calls} prompt_tokens={n_prompt} gen_chars={len(text)}")
        print(f"[llm] resp head: {text[:220]!r}")
        ids = self.loop.tokenizer.encode(text, add_special_tokens=False)
        return type("T", (), {"token_ids": ids, "log_probs": None})()


async def main(args):
    import pandas as pd

    df = pd.read_parquet(args.parquet)
    row = df.iloc[args.row]
    raw_prompt = list(row["prompt"])
    extra_info = dict(row["extra_info"])
    ref = extra_info["ref_image"]
    print(f"[data] row={args.row} ref={ref} task={extra_info['task'][:50]}...")
    assert Path(ref).is_file()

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
    data_cfg = OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})

    loop = Visual2CodeAgentLoop(
        trainer_config=DictConfigWrap(config=cfg),
        server_manager=None,
        tokenizer=tokenizer,
        processor=processor,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config=data_cfg),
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

    # ---- invariants ------------------------------------------------------
    assert out.reward_score is not None
    assert len(out.response_ids) == len(out.response_mask) > 0
    assert sum(out.response_mask) > 0
    mm = out.multi_modal_data or {}
    imgs = mm.get("images") or []
    assert len(imgs) >= 1, "reference image must be in multi_modal_data"

    print(f"[result] rounds={out.num_turns} resp_tokens={len(out.response_ids)} "
          f"trainable={sum(out.response_mask)} images={len(imgs)}")
    print(f"[result] breakdown={json.dumps(out.extra_fields['reward_breakdown'])}")
    print(f"[result] finish={out.extra_fields['v2code_finish_reason']} "
          f"best_sim={out.extra_fields['v2code_best_sim']} work_dir={out.extra_fields['work_dir']}")
    print("[test] Visual2CodeAgentLoop ONLINE OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("V2CODE_TEST_BASE_URL", "http://172.16.0.100:8999/v1"))
    ap.add_argument("--model", default="qwen35-4b")
    ap.add_argument("--parquet", default=str(Path(__file__).parent / "data" / "v2code_val_pool.parquet"))
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    asyncio.run(main(ap.parse_args()))
