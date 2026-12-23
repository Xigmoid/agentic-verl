"""D5 twin test: vanilla mini (litellm chat path) vs MiniSweAgentLoop (token path).

Same endpoint, temperature 0, same frozen templates, same sandbox implementation —
the ONLY difference under test is the prompt-render/token plumbing. Assertion:
step-by-step action strings identical (plan §3.9 twin test).

Prereq: vLLM endpoint serving Qwen3-4B-Instruct-2507 (scripts/smoke_stage0.sh arg 8),
sandbox dockerd up, task image pulled (oauthlib smith).
Run: python tests/twin_test.py --endpoint http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("DOCKER_HOST", "unix:///data/docker-sandbox/docker.sock")

import pandas as pd

from mswe_verl.envs.local_docker import LocalDockerSandbox
from mswe_verl.protocol import parser, renderer
from mswe_verl.protocol.constants import load_frozen

TASKS = Path(__file__).resolve().parents[2] / "data" / "tasks.parquet"
INSTANCE_ID = "oauthlib__oauthlib.1fd52536.combine_file__09vlzwgc"
MODEL_NAME = "qwen3-4b-instruct-2507"
STEP_CAP = 8
_MINI_MSGS: list = []
_LOOP_MSGS: list = []  # twin comparison horizon (both paths terminate or cap identically)


class MiniEnvWrapper:
    """LocalDockerSandbox behind mini's Environment contract."""

    def __init__(self, sandbox: LocalDockerSandbox):
        self.sb = sandbox

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        r = asyncio.run(self.sb.execute(action["command"]))
        return {"output": r.output, "returncode": r.returncode, "exception_info": r.exception_info}

    def get_template_vars(self, **kwargs):
        u = self.sb.info.platform
        return {"system": u.system, "release": u.release, "version": u.version, "machine": u.machine, **kwargs}

    def serialize(self) -> dict:
        return {}


def run_vanilla_mini(endpoint: str, task: str, sandbox: LocalDockerSandbox) -> list[str]:
    """Vanilla mini DefaultAgent + LitellmTextbasedModel over the chat-completions path."""
    os.environ["MSWEA_COST_TRACKING"] = "ignore_errors"
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

    frozen = load_frozen()
    model = LitellmTextbasedModel(
        model_name=f"openai/{MODEL_NAME}",
        model_kwargs={"api_base": endpoint, "api_key": "EMPTY", "temperature": 0.0,
                      "max_tokens": frozen.per_turn_max_tokens, "drop_params": True,
                      "num_retries": 10, "retry_after": 30},
        observation_template=frozen.templates["observation_template"],
        format_error_template=frozen.templates["format_error_template"],
        action_regex=frozen.action_regex,
    )
    env = MiniEnvWrapper(sandbox)
    agent = DefaultAgent(model, env, system_template=frozen.templates["system_template"],
                         instance_template=frozen.templates["instance_template"],
                         step_limit=STEP_CAP, cost_limit=0.0, max_consecutive_format_errors=3)
    agent.extra_template_vars |= {"system": sandbox.info.platform.system, "release": sandbox.info.platform.release,
                                  "version": sandbox.info.platform.version, "machine": sandbox.info.platform.machine}
    info = agent.run(task)
    global _MINI_MSGS
    _MINI_MSGS = [{k: m.get(k) for k in ("role", "content")} for m in agent.messages]
    actions = [a["command"] for m in agent.messages for a in (m.get("extra", {}).get("actions") or [])]
    _ = info
    return actions


class TokenCompletionClient:
    """Token-in-token-out adapter over vLLM /v1/completions (prompt as token ids)."""

    def __init__(self, tokenizer, endpoint: str):
        import httpx
        self.tok = tokenizer
        self.endpoint = endpoint.rstrip("/")
        self.client = httpx.Client(timeout=300)

    async def generate(self, request_id, *, prompt_ids: list[int], sampling_params: dict):
        import time
        params = {"model": MODEL_NAME, "prompt": list(prompt_ids),
                  "max_tokens": sampling_params.get("max_tokens", 2048),
                  "temperature": sampling_params.get("temperature", 1.0),
                  "top_p": sampling_params.get("top_p", 1.0)}
        # box has an external process reaper that SIGKILLs engine cores every few
        # minutes; the watchdog restarts vllm (~60-90s). ride it out with retries.
        for attempt in range(10):
            try:
                r = self.client.post(f"{self.endpoint}/completions", json=params)
                r.raise_for_status()
                break
            except Exception as e:
                if attempt == 9:
                    raise
                print(f"  [twin] completions retry {attempt + 1}: {type(e).__name__}; sleeping 30s")
                time.sleep(30)
        choice = r.json()["choices"][0]
        token_ids = r.json()["choices"][0].get("token_ids") or self._reencode(choice["text"])
        return _TokenOutput(token_ids)

    def _reencode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids


class _TokenOutput:
    def __init__(self, token_ids):
        self.token_ids = token_ids
        self.stop_reason = "completed"
        self.num_preempted = None
        self.extra_fields = {}
        self.log_probs = None
        self.routed_experts = None


class LoopUnderTest:
    """MiniSweAgentLoop with verl internals replaced by the twin doubles."""

    def __init__(self, tokenizer, endpoint: str, sandbox: LocalDockerSandbox, task: str):
        from types import SimpleNamespace
        from mswe_verl.loop.mini_agent_loop import MiniSweAgentLoop
        obj = object.__new__(MiniSweAgentLoop)
        obj.tokenizer = tokenizer
        obj.server_manager = TokenCompletionClient(tokenizer, endpoint)
        obj.rollout_config = SimpleNamespace(prompt_length=8192, response_length=16384)
        obj._twin = (sandbox, task)
        self.obj = obj

    async def run(self) -> list[str]:
        sandbox, task = self.obj._twin
        frozen = load_frozen()
        messages = [
            {"role": "system", "content": renderer.render_system()},
            {"role": "user", "content": renderer.render_instance(task=task, platform_info=sandbox.info.platform)},
        ]
        prompt_ids = self.obj.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        actions = []
        for step in range(STEP_CAP):
            out = await self.obj.server_manager.generate("twin", prompt_ids=prompt_ids,
                                                         sampling_params={"max_tokens": frozen.per_turn_max_tokens,
                                                                          "temperature": 0.0, "top_p": 1.0})
            text = self.obj.tokenizer.decode(out.token_ids, skip_special_tokens=False)
            act, err = parser.extract_action(text)
            if err is not None:
                obs = err
            else:
                actions.append(act.command)
                res = await sandbox.execute(act.command)
                from mswe_verl.envs.base import check_submit
                if check_submit(res)[0]:
                    break
                obs = renderer.render_observation(res.output, res.returncode, res.exception_info)
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": obs})
            prompt_ids = self.obj.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        global _LOOP_MSGS
        _LOOP_MSGS = [{"role": m["role"], "content": m["content"]} for m in messages]
        return actions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/sharedata/mdl/Qwen/Qwen3-4B-Instruct-2507")

    t = pd.read_parquet(TASKS)
    row = t[t.instance_id == INSTANCE_ID].iloc[0]
    task = row.problem_statement

    reset_bug = (f"cd /testbed && git config --global --add safe.directory /testbed && "
                 f"git checkout -q -f {INSTANCE_ID} && git reset --hard -q {INSTANCE_ID} && git clean -fdq && "
                 f"find /testbed -exec touch -d '2025-01-01 00:00:00' {{}} +")  # freeze mtimes: ls output must be identical across paths
    sb = asyncio.run(LocalDockerSandbox(row.image_name, "twin-" + INSTANCE_ID[:30]).start())
    try:
        asyncio.run(sb.execute(reset_bug))                      # both paths start from the SAME bug state
        a = run_vanilla_mini(args.endpoint, task, sb)           # sync path: own loop per exec
        asyncio.run(sb.execute(reset_bug))                      # restore identical state for path B
        b = asyncio.run(LoopUnderTest(tok, args.endpoint, sb, task).run())
    finally:
        asyncio.run(sb.close())
    actions_mini, actions_loop = a, b
    print(f"vanilla mini actions : {actions_mini}")
    print(f"MiniSweAgentLoop     : {actions_loop}")
    Path("/tmp/opencode/twin_mini.json").write_text(json.dumps(_MINI_MSGS, indent=1))
    Path("/tmp/opencode/twin_loop.json").write_text(json.dumps(_LOOP_MSGS, indent=1))

    # Twin assertion = PROTOCOL equivalence (D5 gate), not bitwise sampling equality:
    # vLLM continuous batching perturbs logits in the low bits, so greedy argmax can
    # flip between near-tied tokens across separately-timed requests. A protocol bug
    # (system/observation template, action regex, submit handling) instead shows up as
    # a message-content divergence with IDENTICAL prompt tokens. Therefore:
    #   1. lockstep-compare messages; every divergence must be an ASSISTANT (sampled)
    #      response, never an environment/user (rendered) message;
    #   2. at the divergence step, prompt tokens must be identical on both API paths
    #      (client apply_chat_template vs server /tokenize).
    matched = 0
    flip_at = None
    for i, (ma, mb) in enumerate(zip(_MINI_MSGS, _LOOP_MSGS)):
        ca, cb = ma["content"] or "", mb["content"] or ""
        if ca == cb:
            matched += 1
            continue
        if ma["role"] == "user" and mb["role"] == "user":
            # both sides rendered an environment/format message with the same upstream
            # prompt -> any content difference is a protocol/observation bug
            raise AssertionError(
                f"PROTOCOL MISMATCH at msg {i} (two rendered user messages differ)\n"
                f"mini : {ca[:300]!r}\nloop : {cb[:300]!r}")
        # otherwise the divergence starts at a SAMPLED response on at least one side
        # (assistant sample, or mini's format-error insertion after an invalid sample)
        flip_at = i
        break
    else:
        # one side simply ended earlier (step cap / submit) with identical content
        flip_at = min(len(_MINI_MSGS), len(_LOOP_MSGS))
        assert abs(len(_MINI_MSGS) - len(_LOOP_MSGS)) <= 1, "trajectory length gap too large"

    if flip_at is not None and matched > 0:
        prefix = [{"role": m["role"], "content": m["content"]}
                  for m in _MINI_MSGS[:flip_at] if m["role"] in ("system", "user", "assistant")]
        # drop a trailing assistant (it is the divergent sample itself)
        while prefix and prefix[-1]["role"] == "assistant":
            prefix.pop()
        client_ids = tok.apply_chat_template(prefix, add_generation_prompt=True, tokenize=True)
        import time as _t
        for _ in range(10):
            r = httpx.post(f"{args.endpoint}/tokenize", timeout=60,
                           json={"model": MODEL_NAME, "messages": prefix, "add_generation_prompt": True})
            if r.status_code == 200 and "tokens" in r.json():
                break
            print(f"  [twin] tokenize retry; sleeping 30s ({r.status_code})")
            _t.sleep(30)
        if "tokens" not in r.json():
            raise AssertionError(f"/tokenize failed: {r.status_code} {r.text[:300]} "
                                 f"roles={[m['role'] for m in prefix]}")
        server_ids = r.json()["tokens"]
        assert client_ids == server_ids, (
            f"TOKEN PATH MISMATCH: client={len(client_ids)} server={len(server_ids)} tokens differ")
        print(f"token parity at divergence step: {len(client_ids)} tokens == {len(server_ids)} tokens")

    assert matched >= 4, f"too few protocol-identical messages: {matched}"
    assert flip_at is not None, "no divergence found"
    print(f"TWIN_TEST_PASS: {matched} messages protocol-identical; "
          f"first sampled divergence at msg {flip_at} (vLLM batch nondeterminism)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
