#!/usr/bin/env python3
"""Generate harness/frozen.yaml from the installed mini-swe-agent wheel.

The four templates are copied byte-for-byte from minisweagent's config/default.yaml,
so the parser/renderer in training and evaluation share the exact protocol text with
the reference harness. The output file records its own sha256; `load_frozen()`
validates it at import time (tamper detection, ledger fingerprint).

Run: python harness/build_frozen.py   (idempotent; overwrites frozen.yaml)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
FROZEN_PATH = ROOT / "harness" / "frozen.yaml"

TEMPLATE_KEYS = [
    "system_template",
    "instance_template",
    "observation_template",
    "format_error_template",
]

# Environment variables mini's default.yaml injects into every command execution
# (`environment.env` block), replicated verbatim so rollout == benchmark behavior.
EXEC_ENV = {
    "PAGER": "cat",
    "MANPAGER": "cat",
    "LESS": "-R",
    "PIP_PROGRESS_BAR": "off",
    "TQDM_DISABLE": "1",
}

FROZEN_CONSTANTS = {
    "model_class": "litellm_textbased",
    # mini 2.4.6 LitellmTextbasedModelConfig.action_regex — byte-parity required
    # for the twin test (parser == reference parse_regex_actions).
    "action_regex": r"```mswea_bash_command\s*\n(.*?)\n```",
    "step_limit": 60,
    "cost_limit": 2.0,
    "wall_time_limit_seconds": 1800,
    "max_consecutive_format_errors": 3,
    "obs_truncation": {
        "max_obs_chars": 10000,  # matches the 10000 threshold inside observation_template
        "on_context_overflow": "terminate",
    },
    "per_turn_max_tokens": 2048,
    "sampling": {"temperature": 1.0, "top_p": 1.0},
    "exec_env": EXEC_ENV,
    "sandbox": {
        "cwd": "/testbed",  # sweb.eval images: repo lives at /testbed
        "timeout_s": 60,
        # sweb.eval images activate the repo conda env via /root/.bashrc
        # (same trick as mini's benchmarks/swebench.yaml BASH_ENV).
        "bash_env": "/root/.bashrc",
    },
}


def main() -> int:
    import minisweagent  # noqa: F401  (import check: wheel must be installed)

    from minisweagent.config import builtin_config_dir

    default_cfg = yaml.safe_load((builtin_config_dir / "default.yaml").read_text())
    templates = {}
    for key in TEMPLATE_KEYS:
        # default.yaml stores observation/format_error under `model:`; the two
        # agent-side templates under `agent:`.
        value = default_cfg["model"].get(key, default_cfg["agent"].get(key))
        if value is None:
            print(f"template {key} not found in wheel default.yaml", file=sys.stderr)
            return 1
        templates[key] = value

    doc = {
        "meta": {
            "mini_swe_agent_version": minisweagent.__version__.strip(),
            "frozen_at": "2026-10-21",
            "sha256": "",  # filled below
        },
        **FROZEN_CONSTANTS,
        "templates": templates,
    }
    doc["meta"]["sha256"] = hashlib.sha256(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True).encode("utf-8")
    ).hexdigest()

    FROZEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_PATH.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    print(f"wrote {FROZEN_PATH} (sha256={doc['meta']['sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
