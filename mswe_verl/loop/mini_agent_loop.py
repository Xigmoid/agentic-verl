"""MiniSweAgentLoop — mini-swe-agent 2.4.6 DefaultAgent semantics inside verl.

Output contract (mirrors verl's tool_agent_loop, plan §3.3):
  prompt_ids   = tokens of [system, user(instance)] + generation prompt (first render)
  response_ids = everything after: assistant tokens, template glue, observation tokens
  response_mask= 1 on LLM-generated (assistant) tokens, 0 on glue/observation tokens
  reward_score = SWE-bench verification verdict (0/1), lands on rm_scores last token

Per-sample instantiation (hydra): shared state (SandboxPool, frozen config) lives at
module level. Token accounting = delta method with per-turn prefix-stability assert
(mswe_verl/loop/token_accounting.py).
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

from mswe_verl.envs.base import ExecResult
from mswe_verl.envs.pool import PoolConfig
from mswe_verl.loop.metrics import MetricsCollector
from mswe_verl.loop.token_accounting import dump_trajectory_jsonl
from mswe_verl.protocol import parser, renderer
from mswe_verl.protocol.constants import load_frozen

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

TRAJECTORY_DIR = os.environ.get("MSWE_TRAJECTORY_DIR", "./outputs/mswe_trajectories")


def _pool_config_from_env():
    return PoolConfig(
        max_concurrent=int(os.environ.get("MSWE_SANDBOX_MAX_CONCURRENT", "128")),
        preheat_concurrency=int(os.environ.get("MSWE_SANDBOX_PREHEAT_CONCURRENCY", "32")),
        keep_on_release=os.environ.get("MSWE_SANDBOX_KEEP_ON_RELEASE", "0") == "1",
    )


_POOL = None
_POOL_CFG = None


def get_shared_pool():
    global _POOL, _POOL_CFG
    cfg = _pool_config_from_env()
    if _POOL is None or _POOL_CFG != cfg:
        from mswe_verl.envs.pool import SandboxPool
        _POOL, _POOL_CFG = SandboxPool(cfg), cfg
    return _POOL


@register("mini_swe_agent")
class MiniSweAgentLoop(AgentLoopBase):
    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        frozen = load_frozen()
        instance_id = str(kwargs["instance_id"])
        image = str(kwargs["image_name"])
        group_idx = int(kwargs.get("group_idx", 0) or 0)
        task = str(kwargs.get("problem_statement") or kwargs.get("task") or "")
        request_id = f"mini-{instance_id[:40]}-{group_idx}-{uuid.uuid4().hex[:8]}"
        validate = bool(kwargs.get("validate", False))

        pool = get_shared_pool()
        sandbox = await pool.acquire(instance_id, image, group_idx)
        m = MetricsCollector(instance_id)
        turn_records: list[dict] = []
        reward_extra: dict = {}

        try:
            messages = [
                {"role": "system", "content": renderer.render_system()},
                {"role": "user", "content": renderer.render_instance(task=task,
                                                                     platform_info=sandbox.info.platform)},
            ]
            init_prompt_ids = await self.apply_chat_template(messages)
            assistant_prefix = self._encode_glue("<|im_start|>assistant\n住户\n\n")
            response_ids: list[int] = []
            response_mask: list[int] = []
            full_ids = init_prompt_ids
            finish_reason = ""
            submission = ""
            num_steps = 0
            t_start = time.time()

            # prompt-side budget: apply_chat_template would otherwise left-truncate and
            # silently corrupt the delta bookkeeping — fail closed instead.
            if len(init_prompt_ids) + frozen.per_turn_max_tokens > self.rollout_config.prompt_length:
                finish_reason = "context_overflow"
                m.truncated = True

            for step in range(frozen.step_limit):
                num_steps = step + 1
                if finish_reason == "context_overflow":
                    break
                t0 = time.time()
                out = await self.server_manager.generate(
                    request_id,
                    prompt_ids=full_ids,
                    sampling_params={**sampling_params, "max_tokens": frozen.per_turn_max_tokens,
                                     **frozen.sampling},
                )
                out_ids = list(out.token_ids)
                text = self.tokenizer.decode(out_ids, skip_special_tokens=False)
                m.mark_assistant(text)
                messages.append({"role": "assistant", "content": text})

                action, err_msg = parser.extract_action(text)
                obs_content: str | None
                exec_exc, exec_rc = "", None

                if err_msg is not None:
                    m.format_errors += 1
                    m.consecutive_format_errors += 1
                    obs_content = err_msg
                    if 0 < frozen.max_consecutive_format_errors <= m.consecutive_format_errors:
                        finish_reason = "format"
                else:
                    result: ExecResult = await sandbox.execute(action.command)
                    m.mark_execution(action.command, result)
                    if sandbox.is_submit(result)[0]:
                        m.terminated_correctly = True
                        m.submission = sandbox.is_submit(result)[1]
                        finish_reason = "stop"
                        obs_content = None
                    else:
                        obs_content = renderer.render_observation(result.output, result.returncode,
                                                                  result.exception_info)
                        exec_exc, exec_rc = result.exception_info, result.returncode
                        m.consecutive_format_errors = 0

                if obs_content is not None:
                    messages.append({"role": "user", "content": obs_content})

                # ---- manual token accounting ----
                # The Qwen3.5 chat template normalizes 住户 blocks when re-rendering
                # assistant messages, so re-rendering is NOT prefix-stable. Splice
                # tokens directly instead: identical to the stream vLLM continues from.
                if obs_content is not None:
                    glue_ids = self._encode_glue("<|im_end|>\n<|im_start|>user\n")
                    tail_ids = (self._encode_glue(obs_content)
                                + self._encode_glue("<|im_end|>\n")
                                + assistant_prefix)
                else:
                    glue_ids = self._encode_glue("<|im_end|>\n")
                    tail_ids = []
                delta = list(out_ids) + glue_ids + tail_ids
                full_ids = list(full_ids) + delta
                response_ids += delta
                response_mask += [1] * len(out_ids) + [0] * (len(delta) - len(out_ids))
                turn_records.append({
                    "record_type": "turn", "step": step,
                    "prompt_len": len(full_ids) - len(delta),
                    "response_ids": list(delta),
                    "mask": [1] * len(out_ids) + [0] * (len(delta) - len(out_ids)),
                    "assistant_len": len(out_ids),
                    "finish_reason": finish_reason or None,
                    "exec_exception": exec_exc, "returncode": exec_rc,
                })
                m.mark_turn(time.time() - t0)

                if finish_reason in ("stop", "format"):
                    break
                if len(response_ids) + frozen.per_turn_max_tokens > self.rollout_config.response_length:
                    finish_reason = "context_overflow"
                    m.truncated = True
                    break
                if frozen.wall_time_limit_seconds and time.time() - t_start > frozen.wall_time_limit_seconds:
                    finish_reason = "timeout"
                    m.truncated = True
                    break
            else:
                finish_reason = "step_limit"
                m.step_limit_hit = True
                m.truncated = True

            m.finish_reason = finish_reason or "step_limit"
            m.num_turns = num_steps

            # response budget: hard-truncate to rollout.response_length (worker pads anyway)
            response_ids = response_ids[: self.rollout_config.response_length]
            response_mask = response_mask[: self.rollout_config.response_length]

            reward_value, reward_source, reward_extra = await self._compute_reward(sandbox, kwargs, m)
        finally:
            await pool.release(sandbox)

        trajectory_path = dump_trajectory_jsonl(
            Path(TRAJECTORY_DIR) / time.strftime("%Y%m%d")
            / f"{instance_id[:60]}-g{group_idx}-{uuid.uuid4().hex[:6]}.jsonl",
            instance_id=instance_id,
            prompt_ids=list(init_prompt_ids),
            turns=turn_records,
            extra={"finish_reason": m.finish_reason, "reward": m.reward,
                   "harness_config_sha256": frozen.sha256},
        )
        record = m.to_record(frozen_sha256=frozen.sha256, group_idx=group_idx,
                             agent_name="mini_swe_agent",
                             extra={"trajectory_path": str(trajectory_path)})

        from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
        metrics = AgentLoopMetrics(
            generate_sequences=round(sum(m.turn_wall_times), 4),
            tool_calls=float(m.n_env_calls),
            compute_score=round(m.verify_duration_s, 4),
            num_preempted=-1,
        )
        return AgentLoopOutput(
            prompt_ids=list(init_prompt_ids),
            response_ids=response_ids,
            response_mask=response_mask,
            reward_score=float(reward_value),
            num_turns=num_steps,
            metrics=metrics,
            extra_fields={"record": record, "reward_extra_info": reward_extra,
                          "trajectory_path": str(trajectory_path)},
        )

    def _encode_glue(self, text: str) -> list[int]:
        """Encode chat-template glue / observation text without special-token wrapping."""
        return self.tokenizer(text, add_special_tokens=False).input_ids

    async def _compute_reward(self, sandbox, kwargs, m):
        from mswe_verl.reward.loop_hook import get_reward_backend
        backend = get_reward_backend()
        t0 = time.time()
        value, extra = await backend.compute(sandbox, kwargs)
        m.verify_duration_s = time.time() - t0
        return value, backend.name, extra


