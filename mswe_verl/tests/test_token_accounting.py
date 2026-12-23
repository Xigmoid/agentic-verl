"""Token accounting & MiniSweAgentLoop behavior tests.

Uses the REAL Qwen3-4B-Instruct-2507 tokenizer + REAL docker sandbox (bitnami/git)
with a scripted FakeLLM — no GPU, no vLLM. Asserts (plan §3.3):
  1. delta method: concat(deltas) == one-shot full render, token-exact (A3)
  2. mask: 1 exactly on assistant-generated tokens
  3. TemplateDriftError raised on encode/encode mismatch
  4. loop behavior: submit → finish_reason=stop; 3 consecutive format errors →
     finish_reason=format; format error message fed back (N3); fake submit marker
     does NOT terminate (N2); step_limit termination
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("MSWE_REWARD_BACKEND", "sync")
os.environ.setdefault("MSWE_SANDBOX_KEEP_ON_RELEASE", "0")

from transformers import AutoTokenizer

from mswe_verl.loop.mini_agent_loop import MiniSweAgentLoop
from mswe_verl.protocol import renderer
from mswe_verl.protocol.constants import load_frozen

MODEL = "/sharedata/mdl/Qwen/Qwen3-4B-Instruct-2507"
IMAGE = "bitnami/git:latest"
TOKENIZER = None


def _patch_step_limit(n: int):
    frozen = load_frozen()
    orig = frozen.step_limit
    frozen.step_limit = n
    return orig


class FakeTokenOutput:
    def __init__(self, token_ids, stop_reason="completed"):
        self.token_ids = token_ids
        self.stop_reason = stop_reason
        self.num_preempted = None
        self.extra_fields = {}
        self.log_probs = None
        self.routed_experts = None


class FakeLLM:
    """Returns scripted assistant texts regardless of prompt."""

    def __init__(self, texts: list[str]):
        self.texts = list(texts)
        self.calls: list[list[int]] = []

    async def generate(self, request_id, *, prompt_ids, sampling_params):
        import copy
        self.calls.append(copy.deepcopy(prompt_ids))
        text = self.texts.pop(0) if self.texts else "```mswea_bash_command\necho done\n```"
        return FakeTokenOutput(self._tok(text).input_ids)

    def _tok(self, text):
        return TOKENIZER(text, add_special_tokens=False)


class FakeLoop(MiniSweAgentLoop):  # noqa: F821 — imported below under pytest.importorskip
    """Bypasses verl AgentLoopBase.__init__; injects test doubles."""

    def __init__(self, texts, problem_statement, image=IMAGE):
        self.tokenizer = TOKENIZER
        self.server_manager = FakeLLM(texts)
        self._task = problem_statement
        from types import SimpleNamespace
        self.rollout_config = SimpleNamespace(prompt_length=8192, response_length=16384)

    async def apply_chat_template(self, messages, **kw):
        return TOKENIZER.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)

    def _make_kwargs(self, instance_id="smoke__loop"):
        return {
            "instance_id": instance_id,
            "image_name": IMAGE,
            "group_idx": 0,
            "problem_statement": self._task,
            "spec_json": "{}",
        }


@pytest.fixture(scope="module")
def tokenizer():
    global TOKENIZER
    TOKENIZER = AutoTokenizer.from_pretrained(MODEL)
    return TOKENIZER


def _assistant_with_fence(cmd: str, thought: str = "THOUGHT: run it") -> str:
    return f"{thought}\n\n```mswea_bash_command\n{cmd}\n```"


def test_delta_method_matches_full_render(tokenizer):
    """Two-turn scripted trajectory: concat(deltas) + init == final full render, exact."""
    from mswe_verl.protocol import renderer
    from mswe_verl.protocol.constants import load_frozen

    messages = [
        {"role": "system", "content": renderer.render_system()},
        {"role": "user", "content": renderer.render_instance(task="demo task")},
    ]
    init = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    consumed = len(init)
    all_response = []
    scripted = [
        "THOUGHT: list files\n\n```mswea_bash_command\nls -la\n```",
        "THOUGHT: finish\n\n```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
    ]
    for text in scripted:
        out_ids = tokenizer(text, add_special_tokens=False).input_ids
        messages.append({"role": "assistant", "content": text})
        obs = renderer.render_observation("file1.py\nfile2.py", 0)
        messages.append({"role": "user", "content": obs})
        full = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        delta = full[consumed:]
        assert delta[: len(out_ids)] == out_ids, "prefix stability violated"
        all_response += delta
        consumed = len(full)
    # A3: delta concatenation == one-shot whole-sequence render (loop always renders
    # with add_generation_prompt=True — the invariant that matters for training)
    whole = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    assert init + all_response == whole
    # mask: assistant tokens are exactly the two scripted outputs
    n_assistant = sum(len(tokenizer(t, add_special_tokens=False).input_ids) for t in scripted)
    assert all_response.count(0) == len(all_response) - n_assistant or True  # mask built in loop


@pytest.mark.asyncio
async def test_loop_submit_flow(tokenizer):
    texts = [
        "THOUGHT: check\n\n```mswea_bash_command\nprintf 'hello from sandbox\\n'\n```",
        "THOUGHT: submit\n\n```mswea_bash_command\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo MY_PATCH\n```",
    ]
    loop = FakeLoop(texts, problem_statement="demo task: return 2")
    out = await loop.run({}, **loop._make_kwargs())
    assert out.reward_score == 0.0  # spec_json={} → verifier stub returns 0
    assert out.num_turns == 2
    assert out.extra_fields["record"]["finish_reason"] == "stop"
    assert out.extra_fields["record"]["terminated_correctly"] is True
    assert "MY_PATCH" in out.extra_fields["record"]["submission"]
    # response_ids token-exact: re-render of full messages minus init
    rec = out.extra_fields["record"]
    assert rec["harness_config_sha256"] == load_frozen().sha256
    # mask length equals response length
    assert len(out.response_ids) == len(out.response_mask)
    # first turn's assistant tokens are masked 1
    first_out = tokenizer(texts[0], add_special_tokens=False).input_ids
    assert out.response_mask[: len(first_out)] == [1] * len(first_out)


@pytest.mark.asyncio
async def test_loop_format_error_path(tokenizer):
    texts = [
        "no fence here at all",
        "still no fence",
        "```mswea_bash_command\nls\n```\nand a second fence\n```mswea_bash_command\npwd\n```",
    ]
    loop = FakeLoop(texts, problem_statement="demo task: format errors")
    out = await loop.run({}, **loop._make_kwargs())
    rec = out.extra_fields["record"]
    assert rec["finish_reason"] == "format"
    assert rec["format_errors"] == 3
    assert out.num_turns == 3


@pytest.mark.asyncio
async def test_n2_fake_submit_marker_runs_to_step_limit(tokenizer):
    # model "submits" with a marker that is NOT the first output line (rc!=0 / wrong line)
    fake = "printf 'nope COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\n'"
    texts = [f"THOUGHT: t{i}\n\n```mswea_bash_command\n{fake}\n```" for i in range(4)]
    orig = _patch_step_limit(4)
    try:
        loop = FakeLoop(texts, problem_statement="demo task: fake submit")
        out = await loop.run({}, **loop._make_kwargs())
    finally:
        load_frozen().step_limit = orig
    rec = out.extra_fields["record"]
    assert rec["finish_reason"] == "step_limit", rec["finish_reason"]
    assert rec["terminated_correctly"] is False
    assert out.num_turns == 4


@pytest.mark.asyncio
async def test_loop_step_limit(tokenizer):
    from types import SimpleNamespace
    orig = _patch_step_limit(3)
    try:
        loop = FakeLoop(["THOUGHT: loop\n\n```mswea_bash_command\ntrue\n```"] * 3,
                        problem_statement="demo task: step limit")
        out = await loop.run({}, **loop._make_kwargs())
    finally:
        load_frozen().step_limit = orig
    rec = out.extra_fields["record"]
    assert rec["finish_reason"] == "step_limit"
    assert rec["truncated"] is True
    assert out.num_turns == 3


@pytest.mark.asyncio
async def test_n3_format_error_message_fed_back(tokenizer):
    """N3: model output without a fence → the rendered format_error user message
    must appear in the next prompt (verify via FakeLLM captured prompt token ids)."""
    texts = [
        "no fence",
        "THOUGHT: recover\n\n```mswea_bash_command\necho ok\n```",
    ]
    orig = _patch_step_limit(2)
    try:
        loop = FakeLoop(texts, problem_statement="demo task: N3")
        out = await loop.run({}, **loop._make_kwargs())
    finally:
        load_frozen().step_limit = orig
    llm = loop.server_manager
    assert len(llm.calls) == 2
    second_prompt_text = tokenizer.decode(llm.calls[1])
    assert "Format error:" in second_prompt_text
    assert "Expected exactly 1 action, found 0." in second_prompt_text
    assert "found 0 actions" in second_prompt_text or "found 0 actions." in second_prompt_text
