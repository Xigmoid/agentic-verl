"""SandboxPool: container lifecycle keyed by (instance_id, group_idx).

P1 semantics: acquire → per-episode container; release(keep=False) removes it.
P2 semantics (plan §3.4): preheat() before the generation phase builds containers
concurrently; release(keep=True) retains containers so the verifier can reuse the
same tree; cleanup_batch() removes everything after the training step.

Cap: at most `max_concurrent` live containers; acquire() waits on a semaphore so
the loop's global concurrency (batch × K) is bounded upstream anyway.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from mswe_verl.envs.local_docker import LocalDockerSandbox


@dataclass
class PoolConfig:
    max_concurrent: int = 128
    preheat_concurrency: int = 32
    keep_on_release: bool = False


@dataclass
class _Entry:
    sandbox: LocalDockerSandbox
    in_use: bool = False


class SandboxPool:
    def __init__(self, config: PoolConfig | None = None):
        self.config = config or PoolConfig()
        self._entries: dict[tuple[str, int], _Entry] = {}
        self._sem = asyncio.Semaphore(self.config.max_concurrent)
        self._lock = asyncio.Lock()

    async def acquire(self, instance_id: str, image: str, group_idx: int = 0,
                      *, reuse: bool = True) -> LocalDockerSandbox:
        key = (instance_id, group_idx)
        async with self._lock:
            entry = self._entries.get(key)
            if entry and reuse and not entry.in_use:
                entry.in_use = True
                return entry.sandbox
        await self._sem.acquire()
        try:
            sb = await LocalDockerSandbox(image=image, instance_id=instance_id, tags={"group_idx": group_idx}).start()
        except BaseException:
            self._sem.release()
            raise
        async with self._lock:
            self._entries[key] = _Entry(sandbox=sb, in_use=True)
        return sb

    async def release(self, sandbox: LocalDockerSandbox, *, keep: bool | None = None) -> None:
        keep = self.config.keep_on_release if keep is None else keep
        async with self._lock:
            for key, entry in list(self._entries.items()):
                if entry.sandbox is sandbox:
                    entry.in_use = False
                    if not keep:
                        del self._entries[key]
                    break
        if not keep:
            await sandbox.close()
            self._sem.release()

    async def preheat(self, instance_ids: list[str], images: dict[str, str], group_idx: int = 0) -> dict[str, str]:
        """Concurrently start containers for a batch; returns instance_id → error map."""
        sem = asyncio.Semaphore(self.config.preheat_concurrency)
        errors: dict[str, str] = {}

        async def _one(iid: str) -> None:
            async with sem:
                try:
                    await self.acquire(iid, images[iid], group_idx)
                except Exception as e:  # noqa: BLE001 — record and continue
                    errors[iid] = str(e)[:300]

        await asyncio.gather(*(_one(i) for i in instance_ids))
        return errors

    async def cleanup_batch(self) -> int:
        """Remove all retained containers (end of a training step). Returns count."""
        async with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for e in entries:
            await e.sandbox.close()
            self._sem.release()
        return len(entries)

    @property
    def live(self) -> int:
        return len(self._entries)
