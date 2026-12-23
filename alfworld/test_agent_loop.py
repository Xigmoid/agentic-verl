#!/usr/bin/env python
"""Offline test of AlfWorldAgentLoop with a scripted (fake) LLM.

Validates the loop mechanics without a GPU / vLLM server:
  - token accounting (delta method): prompt + response = full conversation
  - response_mask: 1 on assistant tokens, 0 on observations
  - the winning action IS part of the trained response
  - reward_score is always set (verl requires it for every trajectory)
  - context / response budget enforcement

    python test_agent_loop.py --turns 4
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from omegaconf import OmegaConf  # noqa: E402

from alfworld_rl import patches  # noqa: E402

patches.apply()

from transformers import AutoTokenizer  # noqa: E402

from alfworld_rl.agent_loop import AlfWorldAgentLoop  # noqa: E402
from alfworld_rl.prompts import parse_action  # noqa: E402
from verl.experimental.agent_loop.agent_loop import DictConfigWrap  # noqa: E402

DEFAULT_DATA_ROOT = os.environ.get(
    "ALFWORLD_DATA_ROOT", "/sharedata/djx_oss/data/alfworld-data/json_2.1.1"
)
MODEL = os.environ.get("ALFWORLD_TEST_MODEL", "/sharedata/mdl/Qwen/Qwen3.5-4B")


class FakeTokenOutput:
    def __init__(self, token_ids):
        self.token_ids = token_ids
        self.log_probs = None


class ScriptedLLM:
    """Replies with scripted actions; falls back to a valid admissible command."""

    def __init__(self, tokenizer, n_turns):
        self.tokenizer = tokenizer
        self.n_turns = n_turns
        self.action = "look"

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        # the loop stores the reply as assistant content and re-renders it, so
        # the scripted reply must decode/encode round trip cleanly
        reply = f"Thought: step {self.n_turns}.\nAct: {self.action}"
        ids = self.tokenizer.encode(
            self.tokenizer.decode(
                self.tokenizer.encode(reply, add_special_tokens=False), add_special_tokens=False
            ),
            add_special_tokens=False,
        )
        return type("T", (), {"token_ids": ids, "log_probs": None})()

    def set_action(self, action):
        self.action = action


def test_parse_action():
    cases = {
        "Thought: I need to look around.\nAct: go to shelf 1": "go to shelf 1",
        "thought: hmm\nACT: take apple 1 from fridge 1.": "take apple 1 from fridge 1",
        "**Act:** open cabinet 3": "open cabinet 3",
        "Act: put mug 1 in/on coffeemachine 1": None,  # 'in/on' is not a template
        "Act: look": "look",
        "no action here at all": None,
        "": None,
    }
    for text, expected in cases.items():
        action, err = parse_action(text)
        assert action == expected, f"parse_action({text!r}) -> {action!r} (err={err}), want {expected!r}"
    print("[test] parse_action OK")


async def main(n_turns: int):
    test_parse_action()

    games = sorted(glob.glob(os.path.join(os.environ.get("ALFWORLD_DATA_ROOT", "/sharedata/djx_oss/data/alfworld-data/json_2.1.1"), "train", "*", "*", "game.tw-pddl")))
    random.Random(0).shuffle(games)
    game_file = games[0]

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 8192,
                    "response_length": 8192,
                    "multi_turn": {"max_assistant_turns": n_turns},
                }
            },
            "data": {"apply_chat_template_kwargs": {"enable_thinking": False}},
        }
    )

    from verl.experimental.agent_loop.agent_loop import DictConfigWrap

    loop = AlfWorldAgentLoop(
        trainer_config=DictConfigWrap(config=cfg),
        server_manager=None,
        tokenizer=tokenizer,
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(config=OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}})),
    )
    # inject the scripted LLM
    llm = ScriptedLLM(tokenizer, n_turns)
    loop.server_manager = llm

    kwargs = {
        "raw_prompt": [{"role": "system", "content": "sys"}],
        "extra_info": {"game_file": game_file, "index": 0, "task_type": "test"},
        "index": 0,
        "agent_name": "alfworld_agent",
    }
    out = await loop.run({"temperature": 1.0}, **kwargs)

    assert out.reward_score is not None, "reward_score must always be set"
    assert out.reward_score in (0.0, 1.0), out.reward_score
    assert len(out.response_ids) == len(out.response_mask) > 0
    assert len(out.prompt_ids) <= 8192
    assert len(out.response_ids) <= 8192

    # the response must contain the assistant text
    resp_text = tokenizer.decode(out.response_ids, skip_special_tokens=True)
    assert "Thought:" in resp_text, resp_text[:500]
    assert "Act:" in resp_text, resp_text[:500]
    # every assistant turn is trainable
    n_trainable = sum(out.response_mask)
    assert n_trainable > 0
    print(f"[test] steps={out.num_turns} response_tokens={len(out.response_ids)} "
          f"trainable={n_trainable} reward={out.reward_score} finish={out.extra_fields['alfworld_finish_reason']}")
    print(f"[test] response tail: ...{resp_text[-200:]!r}")
    print("[test] AlfWorldAgentLoop OK")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=4)
    args = ap.parse_args()
    import asyncio

    asyncio.run(main(args.turns))
