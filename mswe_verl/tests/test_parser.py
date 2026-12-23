"""Parser & renderer unit tests.

Contract: mswe_verl.protocol.parser must behave identically to
minisweagent.models.utils.actions_text.parse_regex_actions (twin-test prerequisite).
"""

import re
import subprocess

import pytest
from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_text import parse_regex_actions

from mswe_verl.protocol import parser, renderer
from mswe_verl.protocol.constants import load_frozen

FENCE = "mswea_bash_command"


def _reference(content: str) -> list[str]:
    """Run mini's parse_regex_actions; on FormatError return the sentinel."""
    try:
        return [a["command"] for a in parse_regex_actions(content, action_regex=load_frozen().action_regex,
                                                         format_error_template="E {{actions|length}}")]
    except FormatError:
        return ["<FORMAT_ERROR>"]


CASES = {
    "single": "THOUGHT: hi\n\n```%s\nls -la\n```" % FENCE,
    "single_surrounding_text": "before\n```%s\n\necho hello && ls\n```\nafter text" % FENCE,
    "zero": "no action here at all",
    "two_blocks": "```%s\nls\n```\ntext\n```%s\npwd\n```" % (FENCE, FENCE),
    "bare_bash_fence": "```bash\nls\n```",
    "whitespace_after_fence_name": "```%s   \nls\n```" % FENCE,
    "strip_applies": "```%s\n   ls -la  \n```" % FENCE,
    "multiline_command": "```%s\ncat <<'EOF' > f.py\nimport os\nprint(os)\nEOF\n```" % FENCE,
    "nested_backtick_fence_open": "```%s\necho ```mswea_bash_command\n```" % FENCE,
    "unclosed_fence": "```%s\nls" % FENCE,
    "fence_in_prose": "Use ```python\nprint(1)\n``` then ```%s\nls\n```" % FENCE,
    "empty_command": "```%s\n\n```" % FENCE,
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_parser_matches_reference(name):
    content = CASES[name]
    ours = parser.find_actions(content)
    ref = _reference(content)
    if ref == ["<FORMAT_ERROR>"]:
        assert len(ours) != 1, name
        _, err = parser.extract_action(content, finish_reason=None)
        assert err is not None
        assert "Expected exactly 1 action" in err
    else:
        assert ours == ref == [a for a in ours] and len(ours) == 1, name
        act, err = parser.extract_action(content)
        assert err is None and act.command == ours[0]


def test_submit_output_detection():
    # exact mini semantics: executed output first line + rc
    assert parser.is_submit_output("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", 0)
    assert parser.is_submit_output("  COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nrest", 0)
    assert not parser.is_submit_output("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", 1)
    assert not parser.is_submit_output("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", 0)
    assert not parser.is_submit_output("", 0)
    assert parser.submission_from_output("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nPATCH-HERE") == "PATCH-HERE"


def test_format_error_template_renders_length_and_error():
    _, err = parser.extract_action("no fence", finish_reason="stop")
    assert "found 0 actions" in err
    _, err2 = parser.extract_action("```%s\na\n```\n```%s\nb\n```" % (FENCE, FENCE), finish_reason="stop")
    assert "found 2 actions" in err2


def test_renderer_instance_template():
    out = renderer.render_instance(task="Fix the bug in foo.py",
                                   platform_info=renderer.PlatformInfo("Linux", "5.15.0", "#1 SMP", "x86_64"))
    assert "Fix the bug in foo.py" in out
    assert "Linux 5.15.0 #1 SMP x86_64" in out
    assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in out
    assert "mswea_bash_command" in out


def test_renderer_observation_truncation():
    short = renderer.render_observation("hello", 0)
    assert "<returncode>0</returncode>" in short and "<output>\nhello</output>" in short
    long_out = "x" * 12000
    trunc = renderer.render_observation(long_out, 3)
    assert "<warning>" in trunc and "characters elided" in trunc
    assert "2000 characters elided" in trunc and "<output_head>" in trunc
    assert trunc.count("x") == 10000  # 5000 head + 5000 tail


def test_renderer_observation_exception():
    out = renderer.render_observation("", -1, exception_info="timeout after 30s")
    assert "<exception>An error occurred" in out or "<exception>" in out


def test_frozen_constants():
    f = load_frozen()
    assert f.step_limit == 60 and f.per_turn_max_tokens == 2048
    assert "mswea_bash_command" in f.action_regex
    # regex identical to the reference wheel config
    import minisweagent.models.litellm_textbased_model as m
    assert m.LitellmTextbasedModelConfig.model_fields["action_regex"].default == f.action_regex
