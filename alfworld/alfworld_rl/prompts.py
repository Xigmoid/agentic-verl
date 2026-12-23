"""ReAct prompt + action parsing for ALFWorld."""

from __future__ import annotations

import re
from typing import Optional, Tuple

REACT_SYSTEM_PROMPT = """You are a household robot playing the text game ALFWorld.

At every step you are shown the current state of the world and you must reply with
exactly one action. Always reason briefly first, then give the action.

Reply using exactly this format (two lines):

Thought: <short reasoning about what to do next>
Act: <one action>

The action templates you may use are:

  go to <receptacle>
  open <receptacle>
  close <receptacle>
  take <object> from <receptacle>
  put <object> in <receptacle>
  put <object> on <receptacle>
  move <object> to <receptacle>
  clean <object> with <receptacle>
  heat <object> with <receptacle>
  cool <object> with <receptacle>
  slice <object> with <object>
  toggle <object>
  examine <object or receptacle>
  look
  inventory
  help

Rules:
- Use the exact names that appear in the observations (e.g. "cabinet 1", "apple 2").
  Never invent an object or a receptacle that you have not seen.
- Exactly one action per reply, on the "Act:" line, and nothing else on that line.
- If you already carry the object the task asks for, put it where the task says.
- When the environment reports that the task is done, stop.
"""

# observation wrapper used in the user turns
OBS_TEMPLATE = "Observation: {obs}"

# feedback for a reply that does not contain a parsable action
FORMAT_ERROR_OBS = (
    "Your reply was not in the required format. Reply with exactly two lines:\n"
    "Thought: <reasoning>\n"
    "Act: <one action>"
)

# feedback for an action the environment does not accept
INVALID_ACTION_OBS = "The action '{action}' is not possible right now."

# how the valid commands are rendered
VALID_COMMANDS_TEMPLATE = "Valid commands: {commands}"


_ACTION_PATTERNS = (
    re.compile(r"^go to (?P<x>.+)$"),
    re.compile(r"^open (?P<x>.+)$"),
    re.compile(r"^close (?P<x>.+)$"),
    re.compile(r"^take (?P<x>.+) from (?P<y>.+)$"),
    re.compile(r"^put (?P<x>.+) in (?P<y>.+)$"),
    re.compile(r"^put (?P<x>.+) on (?P<y>.+)$"),
    re.compile(r"^move (?P<x>.+) to (?P<y>.+)$"),
    re.compile(r"^clean (?P<x>.+) with (?P<y>.+)$"),
    re.compile(r"^heat (?P<x>.+) with (?P<y>.+)$"),
    re.compile(r"^cool (?P<x>.+) with (?P<y>.+)$"),
    re.compile(r"^slice (?P<x>.+) with (?P<y>.+)$"),
    re.compile(r"^toggle (?P<x>.+)$"),
    re.compile(r"^use (?P<x>.+)$"),
    re.compile(r"^examine (?P<x>.+)$"),
    re.compile(r"^(?:look|inventory|help)$"),
)

_ACT_RE = re.compile(
    r"^\s*[*`_]*\s*act\s*[*`_]*\s*[:\-]\s*(?P<action>.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_THINK_RE = re.compile(r"^\s*thought\s*[:\-]\s*(?P<thought>.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _clean_action(action: str) -> str:
    """Normalise a raw action string (strip markdown, quotes, trailing dots)."""

    action = action.strip()
    # markdown bold/italic markers, code fences, surrounding quotes
    action = action.replace("**", "").replace("`", "").strip()
    action = action.strip("\"'“”‘’ ")
    action = re.sub(r"\s+", " ", action)
    action = action.rstrip(".").strip()
    return action.lower()


def parse_action(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse ``Thought: ...\\nAct: <action>`` out of a model reply.

    Returns ``(action, error)``; exactly one of the two is ``None``.
    """

    if not text:
        return None, "empty response"

    act_match = None
    for m in _ACT_RE.finditer(text):
        act_match = m  # keep the last one (models sometimes ramble)
    if act_match is None:
        # fall back: a bare action line
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            candidate = _clean_action(line)
            for pattern in _ACTION_PATTERNS:
                if pattern.match(candidate):
                    return candidate, None
        return None, "no 'Act:' line found"

    action = _clean_action(act_match.group("action"))
    if not action:
        return None, "empty action"
    for pattern in _ACTION_PATTERNS:
        if pattern.match(action):
            return action, None
    return None, f"action '{action}' does not match any known action template"


def parse_thought(text: str) -> str:
    match = _THINK_RE.search(text or "")
    if match:
        return match.group("thought").strip()
    return ""
