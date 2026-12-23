"""Delta-method token accounting (plan §3.3, the most error-prone piece).

Convention (PROTOCOL.md §5, identical to verl tool_agent_loop):
  response_ids = tokens from the first assistant token through the last observation token
                 (including chat-template glue between turns);
  response_mask = 1 where the *LLM generated* the token (assistant content),
                  0 for template glue / environment-injected tokens.

Mechanism: at the end of each turn, render the FULL message list with
`add_generation_prompt=True`; the delta against the previous full rendering equals
assistant_ids + glue + observation_ids. We assert `delta[:len(out_ids)] == out_ids`
every turn — a machine check that the chat template is prefix-stable (A3).

Per-turn (prompt_ids, response_ids, mask) tuples are dumped to jsonl for replay
and per-token logprob persistence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class TemplateDriftError(AssertionError):
    """Raised when re-rendering the message list is not prefix-stable w.r.t. the
    assistant token ids the LLM actually produced."""


@dataclass
class TurnRecord:
    step: int
    prompt_len: int
    out_len: int
    obs_len: int
    glue_len: int
    finish_reason: str | None = None


@dataclass
class TokenAccountant:
    tokenizer: object
    max_response_tokens: int
    turns: list[TurnRecord] = field(default_factory=list)
    _step_counter: int = 0

    def tokenize_messages(self, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True
        )

    def close_turn(
        self,
        full_prompt_ids_next: list[int],
        consumed_before: int,
        out_ids: list[int],
        step: int,
    ) -> tuple[list[int], list[int]]:
        """Compute this turn's delta; returns (delta_ids, delta_mask).

        delta_ids starts exactly with out_ids (asserted). mask is 1 on out_ids,
        0 on glue + observation tokens.
        """
        delta = full_prompt_ids_next[consumed_before:]
        if delta[: len(out_ids)] != list(out_ids):
            raise TemplateDriftError(
                f"step {step}: re-rendered sequence diverges from generated tokens at position "
                f"{next((i for i, (a, b) in enumerate(zip(delta, out_ids)) if a != b), min(len(delta), len(out_ids)))}; "
                f"chat template not prefix-stable or decode/encode mismatch"
            )
        glue_len = len(delta) - len(out_ids)
        ids = list(delta)
        mask = [1] * len(out_ids) + [0] * glue_len
        self.turns.append(
            TurnRecord(step=step, prompt_len=consumed_before, out_len=len(out_ids),
                       obs_len=glue_len, glue_len=glue_len)
        )
        self._step_counter = step
        return ids, mask

    @property
    def assistant_tokens(self) -> int:
        return sum(t.out_len for t in self.turns)

    @property
    def observation_tokens(self) -> int:
        return sum(t.obs_len for t in self.turns)


def dump_trajectory_jsonl(
    path: Path,
    *,
    instance_id: str,
    prompt_ids: list[int],
    turns: list[dict],
    extra: dict | None = None,
) -> Path:
    """Per-turn (prompt_ids, response_ids, mask) records → jsonl (replay support)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"instance_id": instance_id, "prompt_ids": prompt_ids, "extra": extra or {},
                            "record_type": "meta"}) + "\n")
        for t in turns:
            f.write(json.dumps(t) + "\n")
    return path
