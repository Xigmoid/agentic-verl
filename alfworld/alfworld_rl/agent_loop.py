"""verl AgentLoop for ALFWorld (ReAct style, text-only).

Contract with verl
------------------
* ``prompt_ids``    : system prompt + first observation (+ generation prompt)
* ``response_ids``  : everything after that - assistant tokens *and* the
                      observation tokens that are fed back into the context
* ``response_mask`` : 1 on assistant tokens (trainable), 0 on observation /
                      chat-template glue tokens (not trainable)
* ``reward_score``  : 1.0 iff the ALFWorld env reported ``won``

Token accounting follows verl's own ``tool_agent_loop`` pattern: the tokens the
LLM produced are appended verbatim (mask 1), and every observation is rendered
standalone as a user turn (which also emits the next-turn generation prompt as
trailing glue, mask 0).  We never re-render the whole conversation - that
approach breaks on Qwen3.x thinking templates whose generation prompt
(``-answer>``) does not match how a completed assistant turn is rendered.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)

from . import config
from .env_pool import get_pool
from .game_env import StepResult
from .prompts import (
    FORMAT_ERROR_OBS,
    INVALID_ACTION_OBS,
    OBS_TEMPLATE,
    REACT_SYSTEM_PROMPT,
    VALID_COMMANDS_TEMPLATE,
    parse_action,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_NOTHING_HAPPENS = "nothing happens"


def _fmt_commands(commands) -> str:
    return ", ".join(commands)


def _valid_set(result: StepResult) -> frozenset:
    return frozenset(c.lower() for c in result.admissible_commands)


@register("alfworld_agent")
class AlfWorldAgentLoop(AgentLoopBase):
    """Multi-turn ReAct loop driving a single ALFWorld game."""

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        extra_info = kwargs.get("extra_info") or {}
        if not isinstance(extra_info, dict):
            extra_info = {}
        game_file = str(extra_info.get("game_file") or "")
        if not game_file:
            raise ValueError(
                "alfworld_agent: dataset row is missing 'extra_info.game_file'; "
                "run preprocess_alfworld.py to build the parquet"
            )

        max_turns = int(
            self.rollout_config.multi_turn.get("max_assistant_turns", None) or config.MAX_STEPS
        )
        per_turn_max_tokens = config.PER_TURN_MAX_TOKENS
        prompt_length = int(self.rollout_config.prompt_length)
        response_length = int(self.rollout_config.response_length)
        show_admissible = config.SHOW_ADMISSIBLE  # never | error | first | always

        pool = get_pool()
        request_id = f"alfworld-{uuid.uuid4().hex}"
        env = await pool.acquire(game_file)

        t_env = 0.0
        t_llm = 0.0
        n_invalid = 0
        n_format_error = 0
        won = False
        finish_reason = "step_limit"
        steps = 0
        extra: dict[str, Any] = {}

        try:
            t0 = time.time()
            result = await pool.reset(env)
            t_env += time.time() - t0

            first_obs = OBS_TEMPLATE.format(obs=result.obs)
            if show_admissible in ("first", "always") and result.admissible_commands:
                first_obs = OBS_TEMPLATE.format(obs=result.obs) + "\n" + VALID_COMMANDS_TEMPLATE.format(
                    commands=_fmt_commands(result.admissible_commands)
                )

            messages = [
                {"role": "system", "content": REACT_SYSTEM_PROMPT},
                {"role": "user", "content": first_obs},
            ]
            prompt_ids = list(await self.apply_chat_template(messages))
            init_prompt_ids = prompt_ids
            response_ids: list[int] = []
            response_mask: list[int] = []

            for step in range(max_turns):
                steps = step + 1
                if len(prompt_ids) + per_turn_max_tokens > prompt_length:
                    finish_reason = "context_overflow"
                    break

                # ---- LLM turn (token-in / token-out) --------------------
                t0 = time.time()
                out = await self.server_manager.generate(
                    request_id,
                    prompt_ids=list(prompt_ids),
                    sampling_params={**sampling_params, "max_tokens": per_turn_max_tokens},
                )
                t_llm += time.time() - t0
                out_ids = list(out.token_ids)
                text = self.tokenizer.decode(out_ids, skip_special_tokens=True)

                # trainable: everything the model produced
                response_ids.extend(out_ids)
                response_mask.extend([1] * len(out_ids))
                prompt_ids = prompt_ids + out_ids

                # ---- env turn -------------------------------------------
                action, err = parse_action(text)
                if action is None:
                    n_format_error += 1
                    obs = FORMAT_ERROR_OBS
                else:
                    if action in _valid_set(result):
                        t0 = time.time()
                        result = await pool.step(env, action)
                        t_env += time.time() - t0
                        obs = result.obs
                    else:
                        n_invalid += 1
                        obs = INVALID_ACTION_OBS.format(action=action)
                    if (
                        show_admissible != "never"
                        and result.admissible_commands
                        and (_NOTHING_HAPPENS in obs.lower() or action not in _valid_set(result))
                    ):
                        obs += "\n" + VALID_COMMANDS_TEMPLATE.format(
                            commands=_fmt_commands(result.admissible_commands)
                        )

                # observation -> user turn (+ next turn's generation prompt as glue)
                obs_ids = list(
                    await self.apply_chat_template(
                        [{"role": "user", "content": obs}], remove_system_prompt=True
                    )
                )
                response_ids.extend(obs_ids)
                response_mask.extend([0] * len(obs_ids))
                prompt_ids = prompt_ids + obs_ids

                if result.won:
                    won = True
                    finish_reason = "success"
                    break
                if len(response_ids) + per_turn_max_tokens > response_length:
                    finish_reason = "response_budget"
                    break

            # ---- reward -------------------------------------------------
            reward = 1.0 if won else 0.0
            if not won:
                if config.INVALID_ACTION_PENALTY and n_invalid:
                    reward += config.INVALID_ACTION_PENALTY * min(n_invalid, 3)
                if config.TIMEOUT_PENALTY and finish_reason in ("step_limit", "response_budget"):
                    reward += config.TIMEOUT_PENALTY

            extra = {
                "game_file": game_file,
                "alfworld_steps": steps,
                "alfworld_won": bool(won),
                "alfworld_finish_reason": finish_reason,
                "alfworld_invalid_actions": n_invalid,
                "alfworld_format_errors": n_format_error,
            }
        finally:
            await pool.release(env)

        # hard truncate: verl pads the response to rollout.response_length and
        # torch.cat() would fail on ragged tensors
        response_ids = response_ids[:response_length]
        response_mask = response_mask[:response_length]

        metrics = AgentLoopMetrics(
            generate_sequences=round(t_llm, 4),
            tool_calls=round(t_env, 4),
            compute_score=0.0,
            num_preempted=-1,
        )
        return AgentLoopOutput(
            prompt_ids=list(init_prompt_ids),
            response_ids=response_ids,
            response_mask=response_mask,
            reward_score=float(reward),
            num_turns=steps,
            metrics=metrics,
            extra_fields=extra,
        )
