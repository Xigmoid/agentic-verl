"""ENV0: per-episode docker sandbox on the *sandbox* dockerd (data-root /data).

Lifecycle per episode (plan §3.4):
  docker run -d <image> sleep infinity   (cpu/mem capped, host network)
  docker exec -w /testbed <cid> bash -c <frozen-env-wrapped command>
  docker rm -f on release (or retain for verifier reuse, plan P2)

All blocking docker calls go through asyncio subprocess. The docker CLI talks to the
sandbox daemon via DOCKER_HOST (default unix:///data/docker-sandbox/docker.sock).
"""

from __future__ import annotations

import asyncio
import os
import shlex
import time
import uuid

from mswe_verl.envs.base import ExecResult, SandboxInfo, build_command, check_submit, platform_probe_cmd
from mswe_verl.protocol.constants import load_frozen
from mswe_verl.protocol.renderer import PlatformInfo

DEFAULT_DOCKER_HOST = "unix:///data/docker-sandbox/docker.sock"


def docker_client_env() -> dict:
    env = dict(os.environ)
    if not env.get("DOCKER_HOST"):
        env["DOCKER_HOST"] = DEFAULT_DOCKER_HOST
    return env


async def _docker(*args: str, timeout: float = 900) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        "docker", *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        env=docker_client_env(),
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, out.decode("utf-8", errors="replace")


class LocalDockerSandbox:
    """One container per episode. Not fork-safe; use from a single asyncio task pool."""

    def __init__(self, image: str, instance_id: str, *, workdir: str | None = None, tags: dict | None = None):
        self.info: SandboxInfo | None = None
        self._image = image
        self._instance_id = instance_id
        self._tags = tags or {}
        self._workdir = workdir  # None → frozen.sandbox.cwd at execute time

    async def start(self) -> "LocalDockerSandbox":
        t0 = time.time()
        name = f"mswe-{self._instance_id.replace('__', '_1776_').lower()[:40]}-{uuid.uuid4().hex[:8]}"
        frozen = load_frozen()
        rc, out = await _docker(
            "run", "-d", "--name", name, "--network=host",
            "--cpus=4", "--memory=8g", "--shm-size=1g",
            "-w", self._workdir or frozen.sandbox["cwd"],
            self._image, "sleep", "infinity",
        )
        if rc != 0:
            raise RuntimeError(f"docker run failed for {self._image}: {out.strip()[:500]}")
        platform = await self._probe_platform()
        self.info = SandboxInfo(
            container_id=name, image=self._image, instance_id=self._instance_id,
            platform=platform, setup_duration_s=time.time() - t0, tags=self._tags,
        )
        return self

    async def _probe_platform(self) -> PlatformInfo:
        res = await self.execute(platform_probe_cmd(), _raw=True, timeout_s=30)
        lines = res.output.splitlines()
        if res.returncode == 0 and len(lines) >= 4:
            return PlatformInfo.from_uname(lines[0].strip(), lines[1].strip(), lines[2].strip(), lines[3].strip())
        import platform as p
        u = p.uname()
        return PlatformInfo(u.system, u.release, u.version, u.machine)

    async def execute(self, cmd: str, timeout_s: int | None = None, _raw: bool = False) -> ExecResult:
        frozen = load_frozen()
        timeout = timeout_s or int(frozen.sandbox["timeout_s"])
        workdir = self._workdir or frozen.sandbox["cwd"]
        wrapped = cmd if _raw else build_command(cmd, timeout)
        t0 = time.time()
        try:
            rc, out = await asyncio.wait_for(
                _docker("exec", "-w", workdir, self.info.container_id, "bash", "-c", wrapped),
                timeout=timeout + 60,
            )
            return ExecResult(output=out, returncode=rc, duration_s=time.time() - t0)
        except asyncio.TimeoutError:
            return ExecResult(
                output="", returncode=-1,
                exception_info=f"An error occurred while executing the command: command timed out after {timeout}s",
            )
        except Exception as e:  # docker CLI itself failed
            return ExecResult.from_exception(e)

    async def git_diff(self) -> str:
        rc, out = await _docker("exec", "-w", self._workdir or load_frozen().sandbox["cwd"],
                                self.info.container_id, "git", "diff")
        return out if rc == 0 else ""

    async def read_file(self, path: str, max_bytes: int = 2_000_000) -> str:
        rc, out = await _docker("exec", self.info.container_id, "sh", "-c",
                                f"head -c {max_bytes} {shlex.quote(path)}")
        return out if rc == 0 else ""

    def is_submit(self, result: ExecResult) -> tuple[bool, str]:
        return check_submit(result)

    async def close(self, keep: bool = False) -> None:
        if self.info is None or self._closed:
            return
        self._closed = True
        if not keep:
            await _docker("rm", "-f", self.info.container_id, timeout=60)

    _closed: bool = False
