#!/usr/bin/env python3
"""Offline tests for search_r1_rl: reward/parse/format + a mock-LLM loop run.

Run:  python search_r1/test_agent_loop.py [--with-retrieval]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from search_r1_rl import qa_reward  # noqa: E402

PASS = FAIL = 0


def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name} {detail}")


def test_parse_turn():
    print("[parse_turn]")
    t, p = qa_reward.parse_turn("<think>reasoning</think><search>what is python</search>")
    check("search after think", (t, p) == ("search", "what is python"))
    t, p = qa_reward.parse_turn("<think>reasoning</think><answer>Beijing</answer>")
    check("answer", (t, p) == ("answer", "Beijing"))
    t, p = qa_reward.parse_turn(
        "<think>reasoning</think><search>what is python</search><think>r2</think><answer>Beijing</answer>"
    )
    check("answer wins over search", (t, p) == ("answer", "Beijing"))
    t, p = qa_reward.parse_turn("no tags at all")
    check("no action -> None", t is None)
    t, p = qa_reward.parse_turn("<think>reasoning</think><search></search>")
    check("empty query -> None", t is None, p or "")
    t, p = qa_reward.parse_turn("<think>reasoning<search>q</search>")
    check("unclosed think -> None", t is None, p or "")


def test_valid_episode():
    print("[is_valid_episode]")
    good_search = (
        "<think>reasoning I need info</think><search>capital of France</search>"
        "<think>the capital is Paris</think><answer>Paris</answer>"
    )
    check("think->search->think->answer valid", qa_reward.is_valid_episode(good_search))
    direct = "<think>it is Paris</think><answer>Paris</answer>"
    check("direct answer valid", qa_reward.is_valid_episode(direct))
    two_answers = direct + "<think><answer>Paris</answer>"
    check("two answers invalid", not qa_reward.is_valid_episode(two_answers))
    after = direct + "extra text"
    check("text after answer invalid", not qa_reward.is_valid_episode(after))
    unbalanced = "<think>oops" + direct
    check("unbalanced think invalid", not qa_reward.is_valid_episode(unbalanced))


def test_compute_reward():
    print("[compute_reward]")
    full = (
        "<think>reasoning</think><search>capital of France</search>"
        "<think>r2</think><answer>Paris</answer>"
    )
    r, info = qa_reward.compute_reward(full, ["Paris"])
    check("EM+format = 1.0", r == 1.0, f"got {r}")
    r, _ = qa_reward.compute_reward(full, ["London"])
    check("format only = 0.3", r == 0.3, f"got {r}")
    r, info = qa_reward.compute_reward("messy no tags", ["Paris"])
    check("nothing = 0.0", r == 0.0)
    # case/punct/article insensitive EM
    r, _ = qa_reward.compute_reward("<think>reasoning<answer>the U.S.A.</answer>", ["usa"])
    check("normalized EM", r == 0.7, f"got {r}")


def test_loop_mock():
    print("[agent loop mock]")
    import httpx

    from search_r1_rl import retriever

    fake_docs = {
        "result": [
            [
                {"document": {"contents": "Paris\nCapital of France."}, "score": 0.9},
                {"document": {"contents": "Eiffel\nTower in Paris."}, "score": 0.5},
            ]
        ]
    }

    async def fake_post(self, url, json=None, **kw):
        class R:
            def raise_for_status(self):
                return None

            def json(self):
                return fake_docs

        return R()

    _orig_post = httpx.AsyncClient.post
    httpx.AsyncClient.post = fake_post  # monkeypatch
    try:
        _run_loop_mock_checks()
    finally:
        httpx.AsyncClient.post = _orig_post  # restore: live-retrieval test needs the real client


def _run_loop_mock_checks():
    import httpx

    from search_r1_rl import retriever
    import search_r1_rl.agent_loop as al

    loop = object.__new__(al.SearchR1AgentLoop)

    class FakeTok:
        def decode(self, ids, skip_special_tokens=True):
            return "".join(ID2TOK.get(i, f"<{i}>") for i in ids)

    turns = [
        "<think>reasoning</think><search>capital of France</search>",  # turn 1: search
        "<think>from docs: Paris is the capital</think><answer>Paris</answer>",  # turn 2: answer
    ]
    state = {"n": 0}

    class FakeSM:
        async def generate(self, request_id, prompt_ids, sampling_params):
            class O:
                token_ids = [100 + state["n"]]

            state["n"] += 1
            return O()

    async def fake_apply(messages, remove_system_prompt=False):
        out = []
        for m in messages:
            out.extend(TOK_TEXT.get(m["content"], [7] * 8))
        return out

    # one "token" per assistant turn; id 7 decodes to "" so the fake
    # observation/chat-glue tokens vanish from the decoded response text
    ID2TOK = {7: "", 100: turns[0], 101: turns[1]}
    TOK_TEXT = {}
    loop.tokenizer = FakeTok()
    loop.server_manager = FakeSM()
    loop.apply_chat_template = fake_apply

    class FakeMT:  # mimics verl BaseConfig.get (attribute-backed .get)
        def get(self, key, default=None):
            return {"max_assistant_turns": 4}.get(key, default)

    class FakeRC:  # mimics verl RolloutConfig (attribute access)
        multi_turn = FakeMT()
        prompt_length = 4096
        response_length = 2048

    loop.rollout_config = FakeRC()
    al.config.PER_TURN_MAX_TOKENS = 512

    class Out:  # minimal AgentLoopOutput stand-in
        def __init__(self, **kw):
            self.__dict__.update(kw)

    al.AgentLoopOutput = Out

    raw_prompt = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Question: what is the capital of France?"},
    ]
    out = asyncio.run(
        loop.run({"temperature": 0.7}, raw_prompt=raw_prompt, extra_info={"target": ["Paris"]})
    )
    check("num_turns == 2", out.num_turns == 2, f"got {out.num_turns}")
    check("reward == 1.0", out.reward_score == 1.0, f"got {out.reward_score}")
    check("mask len == ids len", len(out.response_mask) == len(out.response_ids))
    check("extra em", out.extra_fields["searchr1_em"] is True)
    check("extra finish", out.extra_fields["searchr1_finish_reason"] == "answered")
    # mask pattern: assistant(1) obs(0) assistant(1) -> no trailing obs after answer
    check("mask starts trainable", out.response_mask[0] == 1)

    # format-error path: model outputs garbage every turn
    state["n"] = 0

    async def fake_generate_bad(request_id, prompt_ids, sampling_params):
        class O:
            token_ids = [42]

        return O()

    ID2TOK[42] = "blah blah"
    loop.server_manager.generate = fake_generate_bad
    out = asyncio.run(
        loop.run({"temperature": 0.7}, raw_prompt=raw_prompt, extra_info={"target": ["Paris"]})
    )
    check("format-error turns == max", out.num_turns == 4, f"got {out.num_turns}")
    check("format-error reward == 0.0", out.reward_score == 0.0, f"got {out.reward_score}")
    check("format errors counted", out.extra_fields["searchr1_format_errors"] == 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-retrieval", action="store_true", help="also hit the real /retrieve")
    args = ap.parse_args()

    test_parse_turn()
    test_valid_episode()
    test_compute_reward()
    test_loop_mock()

    if args.with_retrieval:
        print("[live retrieval]")
        from search_r1_rl import retriever

        docs = asyncio.run(retriever.search("who wrote Hamlet"))
        check("retrieval returned docs", len(docs) > 0, str(docs)[:120])
        if docs:
            rendered = retriever.render_passages(docs)
            check("render has Doc 1", rendered.startswith("Doc 1(Title:"))
            print("  sample:", rendered[:160].replace("\n", " | "))

    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
