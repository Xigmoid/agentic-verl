"""Frozen protocol constants.

Single source of truth for training (MiniSweAgentLoop) and evaluation (mini runner /
dev eval). Every consumer must go through `load_frozen()`; the sha256 recorded inside
frozen.yaml is validated on every load, and the hash is what goes into the ledger.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_PKG_ROOT = Path(__file__).resolve().parents[1]
FROZEN_PATH = Path(os.environ.get("MSWE_FROZEN_YAML", _PKG_ROOT / "harness" / "frozen.yaml"))


class FrozenConfig:
    """Read-only view over frozen.yaml with attribute access for the fields we use."""

    def __init__(self, doc: dict, path: Path):
        self._doc = doc
        self.path = path
        self.sha256 = doc["meta"]["sha256"]
        self.mini_version = doc["meta"]["mini_swe_agent_version"]
        self.action_regex: str = doc["action_regex"]
        self.step_limit: int = doc["step_limit"]
        self.cost_limit: float = doc["cost_limit"]
        self.wall_time_limit_seconds: int = doc["wall_time_limit_seconds"]
        self.max_consecutive_format_errors: int = doc["max_consecutive_format_errors"]
        self.max_obs_chars: int = doc["obs_truncation"]["max_obs_chars"]
        self.on_context_overflow: str = doc["obs_truncation"]["on_context_overflow"]
        self.per_turn_max_tokens: int = doc["per_turn_max_tokens"]
        self.sampling: dict = doc["sampling"]
        self.exec_env: dict[str, str] = dict(doc["exec_env"])
        self.sandbox: dict = dict(doc["sandbox"])
        self.templates: dict[str, str] = dict(doc["templates"])
        self.max_model_len: int = int(os.environ.get("MSWE_MAX_MODEL_LEN", "32768"))

    def to_fingerprint(self) -> dict:
        """Ledger fields identifying the harness (sha256 is the single source of truth)."""
        return {
            "harness_config_sha256": self.sha256,
            "harness_config_path": str(self.path),
            "action_regex": self.action_regex,
            "step_limit": self.step_limit,
            "max_obs_chars": self.max_obs_chars,
            "per_turn_max_tokens": self.per_turn_max_tokens,
        }


@lru_cache(maxsize=1)
def load_frozen(path: str | None = None) -> FrozenConfig:
    """Load and validate frozen.yaml. Raises if the recorded sha256 doesn't match."""
    p = Path(path) if path else FROZEN_PATH
    import yaml

    doc = yaml.safe_load(p.read_text())
    recorded = doc["meta"]["sha256"]
    check = {**doc, "meta": {**doc["meta"], "sha256": ""}}
    actual = hashlib.sha256(yaml.safe_dump(check, sort_keys=False, allow_unicode=True).encode("utf-8")).hexdigest()
    if recorded != actual:
        raise ValueError(f"frozen.yaml sha256 mismatch: recorded={recorded} actual={actual} ({p})")
    return FrozenConfig(doc, p)
