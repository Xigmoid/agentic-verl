"""Async pool of ALFWorld game envs, living inside a verl AgentLoopWorker.

Design notes
------------
* One ``GameEnv`` per *concurrent* trajectory.  The n rollouts of a GRPO group
  replay the **same** game, but they run concurrently, so each of them needs
  its own env instance (a TextWorld env is stateful and not re-entrant).
* Loaded envs are cached per game file, so a game is only ``load()``-ed once
  per worker process (loading costs ~0.3s, resetting ~0.15s, stepping ~25ms).
* All blocking calls are pushed to a thread pool so the asyncio event loop of
  the Ray worker is never blocked.  TatSu is patched to be thread safe
  (see ``threadsafe``).
"""

from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from . import config
from .game_env import GameEnv, StepResult


class EnvPool:
    """Per-process pool: ``acquire`` -> ``reset``/``step`` -> ``release``."""

    def __init__(
        self,
        max_envs: Optional[int] = None,
        threads: Optional[int] = None,
        max_idle_per_game: Optional[int] = None,
    ):
        self.max_envs = max_envs if max_envs is not None else config.POOL_MAX_ENVS
        self.max_idle_per_game = (
            max_idle_per_game if max_idle_per_game is not None else config.POOL_MAX_IDLE_PER_GAME
        )
        self.threads = threads if threads is not None else config.POOL_THREADS
        self._executor = ThreadPoolExecutor(max_workers=max(1, self.threads), thread_name_prefix="alfworld-env")
        self._lock = threading.Lock()
        self._idle: dict[str, list[GameEnv]] = defaultdict(list)
        self._live: set[GameEnv] = set()
        self._n_created = 0

    # -- internals -------------------------------------------------------
    def _acquire_sync(self, game_file: str) -> GameEnv:
        with self._lock:
            idle = self._idle.get(game_file)
            while idle:
                env = idle.pop()
                self._live.add(env)
                return env
        # need a fresh env (first rollout of this game, or all cached ones busy)
        env = GameEnv(game_file)
        with self._lock:
            self._live.add(env)
            self._n_created += 1
        return env

    def _release_sync(self, env: GameEnv) -> None:
        with self._lock:
            self._live.discard(env)
            bucket = self._idle[env.game_file]
            if len(bucket) < self.max_idle_per_game and self._n_created <= self.max_envs:
                bucket.append(env)
                return
        env.close()

    # -- public api ------------------------------------------------------
    async def acquire(self, game_file: str) -> GameEnv:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._acquire_sync, game_file)

    async def release(self, env: GameEnv) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._release_sync, env)

    async def reset(self, env: GameEnv) -> StepResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, env.reset)

    async def step(self, env: GameEnv, action: str) -> StepResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, env.step, action)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
        with self._lock:
            for bucket in self._idle.values():
                for env in bucket:
                    env.close()
            self._idle.clear()


_POOL: Optional[EnvPool] = None
_POOL_LOCK = threading.Lock()


def get_pool() -> EnvPool:
    """Process wide pool (one per Ray worker process)."""

    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = EnvPool()
    return _POOL
