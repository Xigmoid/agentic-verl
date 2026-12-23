"""N1–N6 负面测试(PLAN §3.9,可离线跑的部分)。

  N1 stop token —— 需真实 vLLM 对照 → smoke_stage0.sh(GPU 窗口),此处跳过
  N2 自造终止 —— test_token_accounting.py::test_n2_fake_submit_marker_runs_to_step_limit
  N3 无可解析动作 —— test_token_accounting.py::test_n3_format_error_message_fed_back
  N4 验证器 flaky —— mswe_verl.reward.selfcheck.s3_consistency(需真实镜像)
  N5 空策略 —— mswe_verl.reward.selfcheck.s2_empty_policy(需真实镜像,200 题)
  N6 Harbor 协议注入 —— P3 引入 Harbor 后
本文件把可离线验证的协议级断言(N2/N3 的单元版)集中复跑 + frozen 常量守卫。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mswe_verl.protocol import parser
from mswe_verl.protocol.constants import load_frozen


def test_n2_marker_in_middle_of_output_is_not_submit():
    """首行才是判定行;marker 出现在输出中部不得终止。"""
    assert not parser.is_submit_output("some log\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", 0)
    assert not parser.is_submit_output("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", 1)


def test_n3_two_fences_is_format_error():
    text = "```mswea_bash_command\nls\n```\ntext\n```mswea_bash_command\npwd\n```"
    act, err = parser.extract_action(text)
    assert act is None and err and "found 2 actions" in err


def test_frozen_guards():
    """冻结常量守卫:这些值变动必须走 build_frozen 重新生成(sha256 变化进台账)。"""
    f = load_frozen()
    assert f.step_limit == 60
    assert f.max_consecutive_format_errors == 3
    assert f.per_turn_max_tokens == 2048
    assert f.max_obs_chars == 10000
    assert "mswea_bash_command" in f.action_regex


@pytest.mark.skipif(True, reason="N1 needs a real vLLM endpoint; run via scripts/smoke_stage0.sh")
def test_n1_stop_token_repeat_without_stop_ids():
    pass
