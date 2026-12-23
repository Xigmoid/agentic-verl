"""Sandbox interface + submit semantics.

ENV0 = LocalDockerSandbox: one docker container per episode, commands via
`docker exec` (asyncio.to_thread). Primary local Docker environment; ENV1
(swerex) plugs into the same Protocol later.

The Protocol mirrors minisweagent.environments.local.LocalEnvironment.execute's
output contract exactly: {"output": str, "returncode": int, "exception_info": str}
so observation rendering is identical between training and evaluation.
"""

from __future__ import annotations

import asyncio
import shlex
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from mswe_verl.protocol import parser
from mswe_verl.protocol.constants import load_frozen
from mswe_verl.protocol.renderer import PlatformInfo


@dataclass
class ExecResult:
    output: str
    returncode: int
    exception_info: str = ""
    duration_s: float = 0.0

    @classmethod
    def from_exception(cls, e: Exception) -> "ExecResult":
        return cls(output="", returncode=-1, exception_info=f"An error occurred while executing the command: {e}")


@dataclass
class SandboxInfo:
    container_id: str
    image: str
    instance_id: str
    platform: PlatformInfo
    setup_duration_s: float = 0.0
    startup_ok: bool = True
    tags: dict = field(default_factory=dict)


class Sandbox(Protocol):
    info: SandboxInfo

    async def execute(self, cmd: str, timeout_s: int | None = None) -> ExecResult: ...
    async def git_diff(self) -> str: ...
    async def close(self, keep: bool = False) -> None: ...


def check_submit(result: ExecResult) -> tuple[bool, str]:
    """PROTOCOL.md §2: submit decided on the *executed output*, mini semantics."""
    ok = parser.is_submit_output(result.output, result.returncode)
    return ok, parser.submission_from_output(result.output) if ok else ""


def build_command(cmd: str, timeout_s: int) -> str:
    """Wrap a user command with the frozen exec env + BASH_ENV, mirroring mini's
    environment.env + benchmarks/swebench.yaml trick for conda activation.

    docker exec runs a non-login non-interactive shell, so we pass the env inline.
    """
    frozen = load_frozen()
    env_prefix = " ".join(f"{k}={v}" for k, v in frozen.exec_env.items())
    bash_env = frozen.sandbox.get("bash_env", "")
    bash_env_part = f" BASH_ENV={bash_env}" if bash_env else ""
    return f"env {env_prefix}{bash_env_part} timeout -k 5 {timeout_s} bash -c {shlex.quote(cmd)}"


def platform_probe_cmd() -> str:
    # system, release, version, machine — same fields as platform.uname()
    return "uname -s; uname -r; uname -v; uname -m"
