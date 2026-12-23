"""Reward functions for the classic Search-R1 protocol.

Ports the proven pieces of Search-R1's own reward stack:
* ``normalize_answer`` / ``em_check``  — same logic as search-r1 qa_em and
  scripts/verl_multiturn/reward.py in the Search-R1 repo
* format validity — same spirit as their ``is_valid_sequence`` state machine,
  but for the classic `` (think) / <search> / <answer>`` tags
  instead of Hermes tool calls.

Reward table (composite, additive):

    | final answer | format valid | reward                          |
    |--------------|--------------|---------------------------------|
    | correct      | yes          | ACC_SCORE + FORMAT_SCORE (1.0)  |
    | correct      | no           | ACC_SCORE (0.7)                 |
    | wrong / none | yes          | FORMAT_SCORE (0.3)              |
    | wrong / none | no           | 0.0                             |
"""

from __future__ import annotations

import re
import string

TAG_THINK_OPEN = "<think>"
TAG_THINK_CLOSE = "</think>"
TAG_SEARCH_OPEN = "<search>"
TAG_SEARCH_CLOSE = "</search>"
TAG_INFO_OPEN = "<information>"
TAG_INFO_CLOSE = "</information>"
TAG_ANSWER_OPEN = "<answer>"
TAG_ANSWER_CLOSE = "</answer>"

_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_SEARCH_PATTERN = re.compile(r"<search>(.*?)</search>", re.DOTALL)
# observation blocks injected between assistant turns must be stripped before
# the episode-format check, otherwise the retrieved-passage text (which sits
# between </search> and the next think block) always fails the state machine
_INFO_BLOCK_RE = re.compile(
    r"<information>.*?</information>", re.DOTALL
)
_TAG_SPLIT = re.compile(
    r"(<think>|</think>|<search>|</search>|<information>|</information>|<answer>|</answer>)"
)

# text emitted by the loop when a model turn contains no parsable action
FORMAT_ERROR_NUDGE = (
    "Format error: reply with either <think>reasoning</think><search>query</search>"
    " or <think>reasoning</think><answer>your answer</answer>."
)


# ---------------------------------------------------------------------------
# Normalisation + EM (identical to Search-R1 qa_em.em_check)
# ---------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction: str, golden_answers) -> bool:
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    if not normalized_prediction:
        return False
    for golden_answer in golden_answers:
        if normalize_answer(golden_answer) == normalized_prediction:
            return True
    return False


# ---------------------------------------------------------------------------
# Action parsing (per-turn)
# ---------------------------------------------------------------------------


def parse_turn(text: str) -> tuple[str | None, str | None]:
    """Extract the action from one assistant turn.

    Returns ``(action_type, payload)`` where action_type is ``"search"`` or
    ``"answer"``, or ``(None, error)`` when the turn is unparsable.

    Rules (classic Search-R1):
    * reasoning always lives inside a `` (think) block
    * one action per turn: the LAST ``<search>``/``<answer>`` block wins
    * ``<answer>`` takes priority over ``<search>`` if both appear
    * a ``<search>`` must not sit inside an unterminated think block
    """
    if TAG_ANSWER_OPEN in text:
        matches = _ANSWER_PATTERN.findall(text)
        if matches:
            return "answer", matches[-1].strip()
    if TAG_SEARCH_OPEN in text:
        matches = _SEARCH_PATTERN.findall(text)
        if matches:
            query = matches[-1].strip()
            if not query:
                return None, "empty <search> query"
            head = text[: text.rfind(TAG_SEARCH_OPEN)]
            if TAG_THINK_OPEN in head and TAG_THINK_CLOSE not in head:
                return None, "reasoning not closed before <search>"
            return "search", query
    return None, "no <search> or <answer> block found"


# ---------------------------------------------------------------------------
# Whole-episode format validity (classic protocol state machine)
# ---------------------------------------------------------------------------


def is_valid_episode(text: str) -> bool:
    """Strict check over the full decoded response (all assistant turns).

    * tag pairs balanced (think/search/answer)
    * any ``<search>`` appears after a closed think block
    * exactly one ``<answer>`` block and nothing but whitespace after it
    """
    for open_tag, close_tag in (
        (TAG_SEARCH_OPEN, TAG_SEARCH_CLOSE),
        (TAG_ANSWER_OPEN, TAG_ANSWER_CLOSE),
    ):
        if text.count(open_tag) != text.count(close_tag):
            return False
    # NOTE: think tags are intentionally NOT balance-checked here — the
    # Qwen3.x template opens think blocks implicitly (the first one inside
    # the generation prompt, later ones via bare reasoning text), so the
    # raw response legitimately contains more closes than opens. The state
    # machine below enforces the real structural constraints.

    if text.count(TAG_ANSWER_OPEN) != 1:
        return False

    tail = text[text.rfind(TAG_ANSWER_CLOSE) + len(TAG_ANSWER_CLOSE):]
    if tail.strip():
        return False

    state = "start"
    for part in _TAG_SPLIT.split(text):
        if not part or not part.strip():
            continue
        if part not in (
            TAG_THINK_OPEN, TAG_THINK_CLOSE, TAG_SEARCH_OPEN, TAG_SEARCH_CLOSE,
            TAG_INFO_OPEN, TAG_INFO_CLOSE, TAG_ANSWER_OPEN, TAG_ANSWER_CLOSE,
        ):
            if state not in ("in_think", "in_search", "in_answer"):
                if state in ("start", "after_search", "after_think"):
                    # implicit think block: Qwen3.x raw output starts with
                    # bare reasoning (the open tag lives in the template or
                    # is omitted between turns); treat the text as the start
                    # of a new think block
                    state = "in_think"
                    continue
                return False
            continue
        if part == TAG_THINK_OPEN:
            # tolerate re-opening from any pre-answer state: the chat
            # template (or episode_text reconstruction) injects one open per
            # assistant turn, and stripping assistant-echoed <information>
            # blocks can leave adjacent opens — these are artifacts, not
            # protocol violations
            state = "in_think"
        elif part == TAG_THINK_CLOSE:
            if state != "in_think":
                return False
            state = "after_think"
        elif part == TAG_SEARCH_OPEN:
            if state not in ("after_think", "in_think"):
                return False
            state = "in_search"
        elif part == TAG_SEARCH_CLOSE:
            if state != "in_search":
                return False
            state = "after_search"
        elif part in (TAG_INFO_OPEN, TAG_INFO_CLOSE):
            # <information> frames tool output; the model sometimes echoes
            # it verbatim (imitating the observation format). Per protocol
            # it carries no action semantics, so it is NOT supervised:
            # ignore it in any state.
            pass
        elif part == TAG_ANSWER_OPEN:
            if state not in ("after_think", "in_think"):
                return False
            state = "in_answer"
        elif part == TAG_ANSWER_CLOSE:
            if state != "in_answer":
                return False
            state = "end"
    return state == "end"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _reopen_first_think(text: str) -> str:
    """Re-open the first think block.

    The Qwen3.x chat template injects an empty think block into the
    generation prompt (``乐观\\n\\n乐观\\n\\n`` for enable_thinking=False), so
    the raw model output starts *inside* that block: it begins with the
    reasoning content and closes it with ``乐观``. The open tag therefore
    never appears in the decoded response and the episode state machine
    would always fail the tag-balance check. Prepending it restores the
    canonical episode text. Later assistant turns open their own think
    blocks themselves, so the very first open tag is the only missing one.
    """
    if text.lstrip().startswith(TAG_THINK_OPEN):
        return text
    return TAG_THINK_OPEN + "\n" + text


def compute_reward(
    response_text: str,
    golden_answers,
    acc_score: float = 0.7,
    format_score: float = 0.3,
) -> tuple[float, dict]:
    """Composite reward over the full decoded response.

    Returns ``(reward, info_dict)``.
    """
    matches = _ANSWER_PATTERN.findall(response_text)
    answer = matches[-1].strip() if matches else None

    stripped = _INFO_BLOCK_RE.sub("", response_text)
    valid = is_valid_episode(_reopen_first_think(stripped))
    # format credit requires at least one real retrieval: a bare "guess the
    # answer from parametric knowledge" episode otherwise collects
    # FORMAT_SCORE without ever calling the search engine (observed failure
    # mode of the KL-free DAPO run — the policy converged to 10-token
    # no-search guesses)
    valid = valid and response_text.count(TAG_SEARCH_OPEN) >= 1
    em = em_check(answer, golden_answers) if answer is not None else False

    reward = 0.0
    if em:
        reward += acc_score
    if valid:
        reward += format_score

    info = {
        "has_answer": answer is not None,
        "answer": answer,
        "em": bool(em),
        "format_valid": bool(valid),
        "n_search": response_text.count(TAG_SEARCH_OPEN),
    }
    return float(reward), info
