"""Action extraction — byte-parity port of mini 2.4.6 `parse_regex_actions`.

Reference: minisweagent/models/utils/actions_text.py
  actions = [a.strip() for a in re.findall(action_regex, content, re.DOTALL)]
  if len(actions) != 1: raise FormatError(rendered format_error_template)

Submit is NOT decided here: mini executes the command first and checks the output's
first line + returncode (see envs/base.py::check_submit / the loop). This module stays
protocol-pure so tests can compare 1:1 against the reference implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from jinja2 import Environment, StrictUndefined, Template

from mswe_verl.protocol.constants import load_frozen

_SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


@dataclass(frozen=True)
class Action:
    kind: str  # "bash" (submit is decided post-execution, see PROTOCOL.md §2)
    command: str


def compile_action_regex(pattern: str | None = None) -> re.Pattern:
    return re.compile(pattern if pattern is not None else load_frozen().action_regex, re.DOTALL)


def find_actions(text: str, pattern: str | None = None) -> list[str]:
    """Return stripped actions. Never raises — count is caller's business."""
    return [a.strip() for a in compile_action_regex(pattern).findall(text)]


def render_format_error(actions: list[str], finish_reason: str | None = None) -> str:
    """Render the frozen format_error_template exactly as mini does.

    Mini: Template(format_error_template, StrictUndefined).render(
              actions=actions, error=error_msg, finish_reason=...)
    """
    frozen = load_frozen()
    error_msg = f"Expected exactly 1 action, found {len(actions)}."
    return Template(frozen.templates["format_error_template"], undefined=StrictUndefined).render(
        actions=actions, error=error_msg, finish_reason=finish_reason
    )


def extract_action(text: str, finish_reason: str | None = None) -> tuple[Action | None, str | None]:
    """Return (action, error_message). Exactly one of them is not None.

    error_message is the rendered format_error user message to feed back (mini's
    FormatError message content).
    """
    actions = find_actions(text)
    if len(actions) != 1:
        return None, render_format_error(actions, finish_reason=finish_reason)
    return Action(kind="bash", command=actions[0]), None


def is_submit_output(exec_output: str, returncode: int) -> bool:
    """mini's `_check_finished`: first line of (lstripped) output == marker and rc==0."""
    lines = exec_output.lstrip().splitlines(keepends=True)
    return bool(lines) and lines[0].strip() == _SUBMIT_MARKER and returncode == 0


def submission_from_output(exec_output: str) -> str:
    lines = exec_output.lstrip().splitlines(keepends=True)
    return "".join(lines[1:])
