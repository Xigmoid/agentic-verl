"""verl AgentLoop for Search-R1 (classic  tip</search> / <answer> protocol).

Contract with verl
------------------
* ``prompt_ids``    : rendered from the dataset row's chat messages
                      (system instructions + user question, built by
                      preprocess_nq.py)
* ``response_ids``  : assistant turns (mask 1) + ``<information>`` blocks and
                      error nudges rendered as user turns (mask 0)
* ``reward_score``  : composite = ACC_SCORE * EM(final answer) +
                      FORMAT_SCORE * valid think/search/answer structure
                      (see qa_reward.compute_reward)

Token accounting follows the same tool_agent_loop pattern as alfworld_rl:
LLM out_ids appended verbatim (mask 1), each observation rendered standalone
as a user turn (mask 0, includes next-turn generation-prompt glue). Never
re-render the whole conversation - breaks on Qwen3.x thinking templates.

The retrieval service is Search-R1's own FastAPI server (POST /retrieve);
see retriever.py. GRPO determinism: identical queries hit the same faiss
index, so group members share retrieved passages.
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

from . import config, qa_reward
from .retriever import render_passages, search

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_OBS_TEMPLATE = "<information>\n{docs}\n</information>"
_EMPTY_OBS = "<information>\n(no results found)\n</information>"


@register("searchr1_agent")
class SearchR1AgentLoop(AgentLoopBase):
    """Multi-turn search-then-answer loop for QA tasks (NQ, HotpotQA, ...)."""

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        raw_prompt = kwargs.get("raw_prompt")
        if not raw_prompt:
            raise ValueError(
                "searchr1_agent: dataset row is missing 'raw_prompt' messages; "
                "run preprocess_nq.py to build the parquet"
            )
        extra_info = kwargs.get("extra_info") or {}
        golden = self._golden_answers(extra_info)

        max_turns = int(
            self.rollout_config.multi_turn.get("max_assistant_turns", None) or config.MAX_TURNS
        )
        per_turn_max_tokens = config.PER_TURN_MAX_TOKENS
        prompt_length = int(self.rollout_config.prompt_length)
        response_length = int(self.rollout_config.response_length)

        messages = [dict(m) for m in raw_prompt]
        prompt_ids = list(await self.apply_chat_template(messages))
        init_prompt_ids = prompt_ids
        response_ids: list[int] = []
        response_mask: list[int] = []

        request_id = f"searchr1-{uuid.uuid4().hex}"
        t_llm = 0.0
        t_ret = 0.0
        n_search = 0
        n_format_error = 0
        steps = 0
        finish_reason = "no_answer"
        answer_text: str | None = None

        for step in range(max_turns):
            steps = step + 1
            if len(prompt_ids) + per_turn_max_tokens > prompt_length:
                finish_reason = "context_overflow"
                break

            # ---- LLM turn ---------------------------------------------
            t0 = time.monotonic()
            out = await self.server_manager.generate(
                request_id,
                prompt_ids=list(prompt_ids),
                sampling_params={**sampling_params, "max_tokens": per_turn_max_tokens},
            )
            t_llm += time.monotonic() - t0
            out_ids = list(out.token_ids)
            text = self.tokenizer.decode(out_ids, skip_special_tokens=True)

            response_ids.extend(out_ids)
            response_mask.extend([1] * len(out_ids))
            prompt_ids = prompt_ids + out_ids

            # ---- action ------------------------------------------------
            action, payload = qa_reward.parse_turn(text)
            if action is None:
                n_format_error += 1
                obs = qa_reward.FORMAT_ERROR_NUDGE
            elif action == "answer":
                answer_text = payload
                finish_reason = "answered"
                break
            else:  # search
                n_search += 1
                t0 = time.monotonic()
                docs = await search(payload)
                t_ret += time.monotonic() - t0
                rendered = render_passages(docs)
                obs = _OBS_TEMPLATE.format(docs=rendered) if rendered else _EMPTY_OBS

            # observation -> user turn (mask 0, carries next-turn glue)
            obs_ids = list(
                await self.apply_chat_template(
                    [{"role": "user", "content": obs}], remove_system_prompt=True
                )
            )
            response_ids.extend(obs_ids)
            response_mask.extend([0] * len(obs_ids))
            prompt_ids = prompt_ids + obs_ids

            if len(response_ids) + per_turn_max_tokens > response_length:
                finish_reason = "response_budget"
                break

        # ---- reward over the full decoded response ----------------------
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        reward, reward_info = qa_reward.compute_reward(
            response_text, golden, acc_score=config.ACC_SCORE, format_score=config.FORMAT_SCORE
        )

        # hard truncate: verl pads the response to rollout.response_length
        response_ids = response_ids[:response_length]
        response_mask = response_mask[:response_length]

        extra = {
            "question": str(extra_info.get("question", "")),
            "searchr1_turns": steps,
            "searchr1_n_search": n_search,
            "searchr1_format_errors": n_format_error,
            "searchr1_finish_reason": finish_reason,
            "searchr1_em": reward_info["em"],
            "searchr1_format_valid": reward_info["format_valid"],
            "searchr1_answer": reward_info["answer"],
            "retrieval_time": round(t_ret, 4),
            # verl reward_extra_info contract: these keys are hoisted into
            # non_tensor_batch by agent_loop and reach the metric pipeline
            # (val: val-core/<source>/<key>/mean@1; train: critic/... after
            # the metric_utils aggregation), so EM can be tracked separately
            # from the composite reward (0.7*EM + 0.3*format).
            "reward_extra_info": {
                "em": reward_info["em"],
                "format_valid": reward_info["format_valid"],
                "n_search": reward_info["n_search"],
            },
        }
        metrics = AgentLoopMetrics(
            generate_sequences=round(t_llm, 4),
            tool_calls=round(t_ret, 4),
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

    @staticmethod
    def _golden_answers(extra_info: dict) -> list[str]:
        target = extra_info.get("target") or extra_info.get("golden_answers") or []
        if isinstance(target, str):
            target = [target]
        return [str(t) for t in target]
