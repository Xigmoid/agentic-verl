"""Template rendering — single source for all three consumers.

Consumers (all read the same frozen.yaml, hash goes into the ledger → A1/A2):
  1. MiniSweAgentLoop: system/instance/observation/format_error rendering
  2. D4 SFT re-rendering (data/build_sft_from_d4.py)
  3. GRPO initial prompts (data/build_tasks.py → raw_prompt)

Jinja usage matches mini exactly: jinja2.Template(text, undefined=StrictUndefined)
with default env settings (no trim_blocks/lstrip_blocks) — do NOT share a global
Environment object with different flags.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

from jinja2 import StrictUndefined, Template

from mswe_verl.protocol.constants import load_frozen


@dataclass(frozen=True)
class PlatformInfo:
    """Values for instance_template's {{system}} {{release}} {{version}} {{machine}}.

    Sources from the *sandbox* container (uname), matching mini's LocalEnvironment
    semantics where platform describes the execution environment.
    """

    system: str
    release: str
    version: str
    machine: str

    @classmethod
    def from_uname(cls, system: str, release: str, version: str, machine: str) -> "PlatformInfo":
        return cls(system=system, release=release, version=version, machine=machine)

    @classmethod
    def host(cls) -> "PlatformInfo":
        u = platform.uname()
        return cls(system=u.system, release=u.release, version=u.version, machine=u.machine)


def render(template_text: str, **variables) -> str:
    return Template(template_text, undefined=StrictUndefined).render(**variables)


def render_system() -> str:
    frozen = load_frozen()
    return render(frozen.templates["system_template"])


def render_instance(task: str, platform_info: PlatformInfo | None = None, **extra) -> str:
    frozen = load_frozen()
    plat = platform_info or PlatformInfo.host()
    return render(
        frozen.templates["instance_template"],
        task=task,
        system=plat.system,
        release=plat.release,
        version=plat.version,
        machine=plat.machine,
        **extra,
    )


def render_observation(exec_output: str, returncode: int, exception_info: str = "") -> str:
    """Render observation_template with the exact `output` dict shape mini passes."""
    frozen = load_frozen()
    output = {"output": exec_output, "returncode": returncode, "exception_info": exception_info}
    return render(frozen.templates["observation_template"], output=output)
