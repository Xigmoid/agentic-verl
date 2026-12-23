"""Reward wiring: SyncReward (P1) now, RewardLoopWorker (P2) behind the same interface.

Selection via MSWE_REWARD_BACKEND env:
  sync   (default)  — verify inside the episode container, blocking the loop coroutine
                      (P1 smoke scale: reward verification ~1-3 min, acceptable)
  async             — placeholder for the P2 RewardLoopWorker pool (plan §3.5/§6 risk 6:
                      keep sync as fallback switch until async is validated in M3)

Reward contract: compute(sandbox, kwargs) -> (float reward, dict extra_info).
kwargs carries the dataset row fields; the instance spec lives in `spec_json`.
"""

from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)


class RewardBackend:
    name = "base"

    async def compute(self, sandbox, kwargs: dict) -> tuple[float, dict]:
        raise NotImplementedError


class SyncReward(RewardBackend):
    """Synchronous in-loop verification (P1)."""

    name = "sync"

    async def compute(self, sandbox, kwargs: dict) -> tuple[float, dict]:
        from mswe_verl.reward.swebench_verifier import verify

        spec_json = kwargs.get("spec_json") or "{}"
        try:
            instance = json.loads(spec_json) if isinstance(spec_json, str) else dict(spec_json)
        except json.JSONDecodeError:
            return 0.0, {"reward_error": "spec_json unparsable"}
        if not instance.get("instance_id"):
            return 0.0, {"reward_error": "no instance spec"}
        verdict = await verify(sandbox, instance)
        extra = {
            "resolved": verdict.resolved,
            "patch_applied": verdict.patch_applied,
            "tests_found": verdict.tests_found,
            "verifier_error": verdict.error,
        }
        return verdict.passed, extra


class AsyncRewardStub(RewardBackend):
    """P2: offload to verl RewardLoopWorker pool. Not selected until M3 validates it."""

    name = "async"

    def __init__(self):
        raise NotImplementedError(
            "AsyncReward requires reward_loop_worker_handles wiring; use sync until M3"
        )


_BACKEND: RewardBackend | None = None


def get_reward_backend() -> RewardBackend:
    global _BACKEND
    if _BACKEND is None:
        choice = os.environ.get("MSWE_REWARD_BACKEND", "sync")
        if choice == "sync":
            _BACKEND = SyncReward()
        else:
            raise NotImplementedError(f"unknown MSWE_REWARD_BACKEND: {choice}")
    return _BACKEND
