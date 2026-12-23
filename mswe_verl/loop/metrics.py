"""Metrics collection: §8.2 per-instance fields + 8 constraint-internalization metrics
+ 7 training-health metrics (plan §2 loop/metrics.py).

Everything that goes into the ledger (eval/ledger.py) is produced here, so a missing
field is a construction-time error, not an aggregation-time surprise.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class MetricsCollector:
    instance_id: str
    started_at: float = field(default_factory=time.time)

    # ---- constraint internalization (8) ----
    format_errors: int = 0                 # total format-error turns
    consecutive_format_errors: int = 0     # mini semantics: reset on any clean step
    n_actions_parsed: int = 0              # turns with exactly one fence
    submit_attempted: bool = False         # any submit-marker output seen
    terminated_correctly: bool = False     # submit with rc==0 (mini Submitted)
    step_limit_hit: bool = False
    context_overflow: bool = False         # truncated by max_model_len guard
    wall_time_exceeded: bool = False
    cost_exceeded: bool = False

    # ---- per-turn bookkeeping ----
    n_model_calls: int = 0
    n_env_calls: int = 0
    assistant_chars: int = 0
    observation_chars: int = 0
    turn_wall_times: list[float] = field(default_factory=list)

    # ---- terminal state ----
    finish_reason: str = ""                # stop | step_limit | context_overflow | format | timeout | cost
    truncated: bool = False
    submission: str = ""
    cost_usd: float = 0.0                  # local vLLM: price*0 → 0.0 unless priced

    # ---- reward ----
    reward: float | None = None
    reward_source: str = ""                # sync | async | none
    verify_duration_s: float = 0.0

    def mark_assistant(self, text: str) -> None:
        self.n_model_calls += 1
        self.assistant_chars += len(text)

    def mark_execution(self, command: str, result) -> None:
        self.n_env_calls += 1

    def mark_turn(self, duration_s: float) -> None:
        self.turn_wall_times.append(duration_s)

    def elapsed(self) -> float:
        return time.time() - self.started_at

    def to_record(self, *, frozen_sha256: str, group_idx: int, agent_name: str,
                  extra: dict | None = None) -> dict:
        """Full §8.2 row. Missing-required-field errors surface here (plan §3.10)."""
        record = {
            "instance_id": self.instance_id,
            "group_idx": group_idx,
            "agent_name": agent_name,
            "harness_config_sha256": frozen_sha256,
            "finish_reason": self.finish_reason,
            "truncated": self.truncated,
            "terminated_correctly": self.terminated_correctly,
            "submission": self.submission,
            "reward_score": self.reward,
            "reward_source": self.reward_source,
            "verify_duration_s": self.verify_duration_s,
            "num_turns": self.n_model_calls,
            "n_env_calls": self.n_env_calls,
            "format_errors": self.format_errors,
            "assistant_tokens_chars": self.assistant_chars,
            "observation_chars": self.observation_chars,
            "wall_time_s": round(self.elapsed(), 3),
            "turn_wall_time_p50_s": _percentile(self.turn_wall_times, 50),
            "turn_wall_time_p95_s": _percentile(self.turn_wall_times, 95),
            "cost_usd": self.cost_usd,
        }
        if extra:
            record.update(extra)
        missing = [k for k, v in record.items() if v is None and k != "reward_score"]
        if missing:
            raise ValueError(f"ledger record missing required fields: {missing}")
        return record


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    idx = min(len(vs) - 1, max(0, int(round((q / 100) * (len(vs) - 1)))))
    return round(vs[idx], 4)
