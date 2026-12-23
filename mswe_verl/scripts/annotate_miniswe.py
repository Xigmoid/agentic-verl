#!/usr/bin/env python
"""Collect SFT trajectories for SWE-smith with a local teacher via mini-swe-agent.

Pipeline per task:
  1. Start a swesmith container (mini-swe-agent DockerEnvironment, host network).
  2. Relocate /testbed/.git to /opt/agl_tmp (anti-cheat, same as smith_agent.py).
  3. Run the mini-swe-agent agent loop with the EXACT smith_agent protocol
     (system/instance prompts, one-bash-block parsing, observation format,
     forbidden-action guardrails, submit marker).
  4. Capture `git diff HEAD`, restore F2P tests from HEAD~1, run pytest, and
     keep the trajectory only when every F2P (and file-scoped P2P) test passes.
  5. Append the trajectory to sft_success.jsonl; failures go to failed.jsonl.

Usage:
  python annotate_miniswe.py --workers 6 --limit 200
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from jinja2 import StrictUndefined, Template

log = logging.getLogger("annotate")

SMITH_AGENTS_DIR = "/sharedata/djx_oss/agent-lightning/examples/swe_smith/agents"
sys.path.insert(0, SMITH_AGENTS_DIR)
import smith_agent  # noqa: E402  (prompts + protocol helpers, verified in RL harness)

from minisweagent.agents.default import DefaultAgent  # noqa: E402
from minisweagent.environments.docker import DockerEnvironment  # noqa: E402
from minisweagent.exceptions import FormatError, Submitted  # noqa: E402
from minisweagent.models.litellm_model import LitellmModel  # noqa: E402
from minisweagent.models.litellm_textbased_model import (  # noqa: E402
    LitellmTextbasedModel,
    LitellmTextbasedModelConfig,
)

DATA_DIR = Path("/sharedata/djx_oss/agentic_rl/mswe_verl/data/raw")
OUT_DIR = Path("/sharedata/djx_oss/agentic_rl/mswe_verl/data/sft")
TRAJ_DIR = OUT_DIR / "trajs"

GIT_BASE = "git --git-dir=/opt/agl_tmp --work-tree=/testbed -c safe.directory='*' "
HIDDEN_GIT = "/opt/agl_tmp"

# jinja-safe instance prompt: INSTANCE_PROMPT uses str.format for {problem_statement}
INSTANCE_TEMPLATE = smith_agent.INSTANCE_PROMPT.replace("{problem_statement}", "{{ problem_statement }}")

# smith protocol: exactly one ```bash block (same regex as the RL harness)
FORMAT_ERROR_TEMPLATE = (
    "{% if finish_reason in ('length', 'tool_calls') %}"
    "Your previous response reached the output token limit (finish_reason={{ finish_reason }}) "
    "before you produced a complete action, so it was cut off. Respond more concisely and provide "
    "exactly one action in the required format. If you need to think more, do so briefly."
    "{% else %}"
    "Format error:\n\n<error>\nExpected EXACTLY ONE bash code block, found {{ actions|length }}.\n</error>\n\n"
    "Please always provide EXACTLY ONE action in a single triple-backtick bash block, as shown in "
    "<response_example>.\n\n<response_example>\nTHOUGHT: brief reasoning about the action you want to "
    "perform.\n\n```bash\n<your_command>\n```\n</response_example>\n\n"
    "If you have completed your assignment, consult the first message about how to submit your solution."
    "{% endif %}"
)

OBS_TEMPLATE = """{% if output.exception_info -%}
<returncode>-1</returncode>
<warning>
The command failed to execute: {{ output.exception_info }}
</warning>
{% else -%}
<returncode>{{ output.returncode }}</returncode>
{% endif -%}
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can use head, tail or sed to view a smaller number of lines selectively.
If you're using grep or find and it produced too much output, use a more selective search pattern.
If you really need the full output, redirect it to a file and search within it.
</warning>
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ output.output | length - 10000 }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}"""


class SmithTextModelConfig(LitellmTextbasedModelConfig):
    action_regex: str = smith_agent._ACTION_RE.pattern
    format_error_template: str = FORMAT_ERROR_TEMPLATE
    observation_template: str = OBS_TEMPLATE


class SmithTextModel(LitellmTextbasedModel):
    """Text-based model wired to the local teacher endpoint with smith protocol.

    NOTE: calls LitellmModel.__init__ directly because LitellmTextbasedModel.__init__
    hardcodes its own config_class.
    """

    def __init__(
        self, api_base: str, model_name: str, temperature: float, max_tokens: int, thinking: bool = False, **kwargs
    ):
        import litellm

        self.thinking = thinking
        LitellmModel.__init__(
            self,
            config_class=SmithTextModelConfig,
            model_name=model_name,
            model_kwargs={
                "api_base": api_base,
                "api_key": "dummy",
                "temperature": temperature,
                "top_p": 0.95,
                "max_tokens": max_tokens,
                "timeout": 600,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": thinking}},
            },
            cost_tracking="ignore_errors",
        )
        # A 400 (e.g. context overflow) must abort instead of retrying forever.
        self.abort_exceptions = list(LitellmModel.abort_exceptions) + [litellm.exceptions.BadRequestError]

    def _parse_actions(self, response) -> list[dict]:
        """In thinking mode, parse the action from the section AFTER </think>.

        Bash examples inside the thinking block must not count as actions."""
        content = response.choices[0].message.content or ""
        if self.thinking and "</think>" in content:
            content = content.split("</think>")[-1]
        actions = re.findall(self.config.action_regex, content, re.DOTALL)
        if len(actions) != 1:
            raise FormatError(
                {
                    "role": "user",
                    "content": Template(
                        self.config.format_error_template, undefined=StrictUndefined
                    ).render(
                        actions=actions,
                        error=f"Expected exactly 1 action, found {len(actions)}.",
                        finish_reason=response.choices[0].finish_reason,
                    ),
                    "extra": {"finish_reason": response.choices[0].finish_reason},
                }
            )
        return [{"command": actions[0].strip()}]


class SmithAgent(DefaultAgent):
    """DefaultAgent + smith_agent's forbidden-action guardrail."""

    def execute_actions(self, message: dict) -> list[dict]:
        for action in message.get("extra", {}).get("actions", []):
            reason = smith_agent._forbidden_action(action.get("command", ""))
            if reason is not None:
                obs = smith_agent.render_observation(1, reason, 10000)
                return self.add_messages(self.model.format_message(role="user", content=obs))
        return super().execute_actions(message)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return json.loads(value)


_TESTY_PATH_RE = re.compile(r"(?:^|/)(?:tests?|testing)/|/test_[^/]+\.py$|(?:^|/)conftest\.py$", re.I)


def filter_patch(patch: str, protected: set[str]) -> str:
    """Drop per-file sections that touch F2P test files or test-ish paths."""
    if not patch.strip():
        return ""
    sections: list[list[str]] = []
    cur: list[str] | None = None
    for line in patch.splitlines(keepends=True):
        if line.startswith("diff --git "):
            cur = [line]
            sections.append(cur)
        elif cur is not None:
            cur.append(line)
        else:
            cur = [line]
            sections.append(cur)
    kept: list[str] = []
    for sec in sections:
        header = sec[0]
        m = re.search(r'diff --git a/(\S+) b/(\S+)', header)
        a_path, b_path = (m.group(1), m.group(2)) if m else ("", "")
        if a_path in protected or b_path in protected or _TESTY_PATH_RE.search(b_path or a_path):
            continue
        kept.extend(sec)
    return "".join(kept)


def container_exec(env: DockerEnvironment, command: str, timeout: int = 300) -> tuple[str, int]:
    out = env.execute({"command": command}, timeout=timeout)
    return out.get("output", ""), out.get("returncode", -1)


def write_patch_to_container(env: DockerEnvironment, patch: str, path: str = "/tmp/agl_model.patch") -> bool:
    """Write a patch into the container via stdin; returns success."""
    cid = env.container_id
    if not cid:
        return False
    try:
        proc = subprocess.run(
            ["docker", "exec", "-i", cid, "bash", "-lc", f"cat > {path}"],
            input=patch, text=True, capture_output=True, timeout=60,
        )
        return proc.returncode == 0
    except Exception:
        return False


def inject_bug(env: DockerEnvironment, bug_patch: str) -> tuple[bool, str]:
    """Apply the bug-inducing patch (dataset `patch` column) to the worktree."""
    if not bug_patch.strip():
        return False, "no bug patch"
    if not write_patch_to_container(env, bug_patch, "/tmp/agl_bug.patch"):
        return False, "failed to write bug patch"
    out, rc = container_exec(env, "cd /testbed && git apply --whitespace=nowarn /tmp/agl_bug.patch", timeout=120)
    return rc == 0, out[-300:]


def precheck_bug(env: DockerEnvironment, f2p: list[str]) -> tuple[bool, str]:
    """The bug must be real: at least one F2P test has to FAIL in the broken worktree."""
    node_args = " ".join(smith_agent._shq(t) for t in f2p[:8])
    output, _ = container_exec(
        env, f"cd /testbed && python -m pytest --color=no -q -p no:cacheprovider {node_args}", timeout=600
    )
    if "failed" in output or "error" in output:
        return True, "bug present"
    return False, f"F2P passes on broken repo: {output.strip().splitlines()[-1] if output.strip() else 'no output'[:80]}"


def prepare_git(env: DockerEnvironment, hidden: bool = True) -> None:
    """Normalize git state: relocate .git (anti-cheat) and commit the pristine
    worktree, because swesmith images ship an index that only partially tracks
    the tree (agent edits would otherwise be invisible to `git diff HEAD`)."""
    if hidden:
        container_exec(env, "mv /testbed/.git /opt/agl_tmp 2>/dev/null || true", timeout=60)
        base = GIT_BASE
    else:
        base = "git -c safe.directory='*' "
    container_exec(
        env,
        f"cd /testbed && {base} add -A && {base} -c user.email=agl@local -c user.name=agl commit -q -m pristine",
        timeout=300,
    )


def evaluate_instance(env: DockerEnvironment, image: str, f2p: list[str], p2p: list[str], patch: str, bug_patch: str) -> tuple[bool, str]:
    """Official-style grading: apply the (test-file-filtered) patch to a FRESH
    container from the same image, then require all F2P (+ file-scoped P2P) to pass."""
    if not f2p:
        return False, "no FAIL_TO_PASS"
    f2p_files = sorted({t.split("::", 1)[0] for t in f2p})
    p2p_scope = [t for t in p2p if any(t.startswith(f) for f in f2p_files)]
    nodes = f2p + p2p_scope

    eval_env: DockerEnvironment | None = None
    try:
        eval_env = DockerEnvironment(
            image=image,
            cwd="/testbed",
            run_args=["--rm", "--network", "host", "--memory", "8g", "--cpus", "4"],
            env={"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "TQDM_DISABLE": "1"},
            timeout=900,
            container_timeout="1h",
            pull_timeout=600,
        )
        if not patch.strip():
            return False, "empty patch"
        ok, why = inject_bug(eval_env, bug_patch)
        if not ok:
            return False, f"bug inject failed in eval: {why}"
        prepare_git(eval_env, hidden=False)
        if not write_patch_to_container(eval_env, patch):
            return False, "failed to write patch into eval container"
        out, rc = container_exec(eval_env, "cd /testbed && git apply --whitespace=nowarn /tmp/agl_model.patch", timeout=120)
        if rc != 0:
            return False, f"git apply failed: {out[-200:]}"
        _, rc = container_exec(eval_env, "python -c 'import xdist'", timeout=60)
        xdist_flag = "-n4" if rc == 0 else "-p no:xdist"
        node_args = " ".join(smith_agent._shq(t) for t in nodes)
        output, rc = container_exec(
            eval_env,
            f"cd /testbed && python -m pytest --color=no -rA -p no:cacheprovider {xdist_flag} {node_args}",
            timeout=900,
        )
        timed_out = rc == -1 or "timed out after" in output
        statuses = smith_agent.parse_test_statuses(output)
        f2p_pass = [t for t in f2p if statuses.get(t) in ("PASSED", "XFAIL")]
        p2p_ok = [t for t in p2p_scope if statuses.get(t) in ("PASSED", "XFAIL")]
        resolved = not timed_out and len(f2p_pass) == len(f2p) and len(p2p_ok) == len(p2p_scope)
        reason = (
            f"{'TIMEOUT ' if timed_out else ''}F2P {len(f2p_pass)}/{len(f2p)}, P2P {len(p2p_ok)}/{len(p2p_scope)}"
        )
        return resolved, reason
    finally:
        if eval_env is not None:
            try:
                eval_env.cleanup()
            except Exception:
                pass


def capture_patch(env: DockerEnvironment) -> str:
    out, _ = container_exec(env, f"{GIT_BASE} -c core.fileMode=false diff HEAD", timeout=120)
    return out


def clean_messages(messages: list[dict]) -> list[dict]:
    return [{"role": m.get("role", ""), "content": m.get("content", "")} for m in messages]


_LOCK = threading.Lock()
_SUCC_PATH = OUT_DIR / "sft_success.jsonl"
_FAIL_PATH = OUT_DIR / "failed.jsonl"
_INVALID_PATH = OUT_DIR / "invalid.jsonl"


def append_jsonl(path: Path, record: dict) -> None:
    with _LOCK:
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_one(task: dict, args) -> str:
    instance_id = task["instance_id"]
    suffix = ".think" if args.thinking else ""
    traj_path = TRAJ_DIR / f"{instance_id.replace('/', '__')}{suffix}.traj.json"
    if traj_path.exists():
        return "skip"
    env: DockerEnvironment | None = None
    t0 = time.time()
    try:
        env = DockerEnvironment(
            image=task["image_name"],
            cwd="/testbed",
            run_args=["--rm", "--network", "host", "--memory", "8g", "--cpus", "4"],
            env={"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R", "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1"},
            timeout=args.cmd_timeout,
            container_timeout="6h",
            pull_timeout=600,
        )
        # inject the bug FIRST (worktree-level git apply), then snapshot the
        # broken state as pristine commit, then verify the bug is real
        ok, why = inject_bug(env, task["bug_patch"])
        if not ok:
            append_jsonl(_INVALID_PATH, {"instance_id": instance_id, "reason": f"bug inject failed: {why}"})
            return "invalid"
        prepare_git(env, hidden=True)
        ok, why = precheck_bug(env, task["f2p"])
        if not ok:
            append_jsonl(_INVALID_PATH, {"instance_id": instance_id, "reason": why})
            return "invalid"

        model = SmithTextModel(args.api_base, args.model, args.temperature, args.max_tokens, thinking=args.thinking)
        agent = SmithAgent(
            model,
            env,
            system_template=smith_agent.SYSTEM_PROMPT,
            instance_template=INSTANCE_TEMPLATE,
            step_limit=args.max_turns,
            cost_limit=0,
            wall_time_limit_seconds=400,
            max_consecutive_format_errors=3,
            output_path=traj_path,
        )
        exit_extra = {}
        error: str | None = None
        try:
            exit_extra = agent.run(problem_statement=task["problem_statement"])
        except Exception as exc:  # overflow/limits/abort: trajectory was still saved
            error = f"{type(exc).__name__}: {exc}"[:300]

        f2p, p2p = task["f2p"], task["p2p"]
        raw_patch = capture_patch(env)
        protected = {t.split("::", 1)[0] for t in f2p}
        patch = filter_patch(raw_patch, protected)
        resolved, eval_reason = evaluate_instance(env, task["image_name"], f2p, p2p, patch, task["bug_patch"])
        record = {
            "instance_id": instance_id,
            "image_name": task["image_name"],
            "repo": task["repo"],
            "problem_statement": task["problem_statement"],
            "patch": patch,
            "FAIL_TO_PASS": f2p,
            "PASS_TO_PASS": p2p,
            "resolved": resolved,
            "exit_status": exit_extra.get("exit_status", error or "unknown"),
            "n_model_calls": agent.n_calls,
            "n_turns": agent.n_calls,
            "max_prompt_tokens": max(
                (
                    ((m.get("extra", {}).get("response", {}) or {}).get("usage", {}) or {}).get(
                        "prompt_tokens", 0
                    )
                    for m in agent.messages
                ),
                default=0,
            ),
            "eval_reason": eval_reason,
            "thinking": args.thinking,
            "messages": clean_messages(agent.messages) if resolved else [],
            "wall_time_s": round(time.time() - t0, 1),
        }
        if resolved:
            append_jsonl(_SUCC_PATH, record)
            return "solved"
        append_jsonl(_FAIL_PATH, {k: v for k, v in record.items() if k != "messages"})
        return f"unsolved ({eval_reason})"
    except Exception as exc:
        append_jsonl(_FAIL_PATH, {"instance_id": instance_id, "error": f"{type(exc).__name__}: {exc}"[:300]})
        return f"error ({type(exc).__name__})"
    finally:
        if env is not None:
            try:
                env.cleanup()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="openai/qwen3.8")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--cmd-timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking mode (trajectory keeps </think>)")
    parser.add_argument("--limit", type=int, default=0, help="max tasks to run (0 = all matching)")
    parser.add_argument("--per-image-cap", type=int, default=0, help="cap tasks per image (0 = no cap)")
    parser.add_argument("--shard", type=int, default=0, help="shard index (of --num-shards)")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-tag", default="", help="output file tag (default: shard index)")
    parser.add_argument("--parquet", default=str(DATA_DIR / "d2_swe_smith.train.parquet"))
    parser.add_argument("--traj-dir", default="", help="override trajectory output dir (e.g. for eval runs)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    global TRAJ_DIR
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    if args.traj_dir:
        TRAJ_DIR = Path(args.traj_dir)
        TRAJ_DIR.mkdir(parents=True, exist_ok=True)
    global _SUCC_PATH, _FAIL_PATH, _INVALID_PATH
    tag = args.shard_tag or f"shard{args.shard}{'-think' if args.thinking else ''}"
    _SUCC_PATH = OUT_DIR / f"sft_success_{tag}.jsonl"
    _FAIL_PATH = OUT_DIR / f"failed_{tag}.jsonl"
    _INVALID_PATH = OUT_DIR / f"invalid_{tag}.jsonl"

    df = pd.read_parquet(args.parquet)
    local = subprocess.run(["docker", "images", "--format", "{{.Repository}}"], capture_output=True, text=True)
    local_images = {line for line in local.stdout.splitlines() if "swesmith" in line}
    df = df[df.image_name.isin(local_images)].sort_values("instance_id")
    if args.num_shards > 1:
        df = df.iloc[args.shard::args.num_shards]
    if args.per_image_cap > 0:
        df = df.groupby("image_name", group_keys=False).head(args.per_image_cap)
    if args.limit > 0:
        df = df.head(args.limit)
    tasks = [
        {
            "instance_id": r.instance_id,
            "image_name": r.image_name,
            "repo": r.repo,
            "problem_statement": r.problem_statement,
            "bug_patch": r.patch,
            "f2p": _as_list(r.FAIL_TO_PASS),
            "p2p": _as_list(r.PASS_TO_PASS),
        }
        for r in df.itertuples(index=False)
    ]
    log.info("tasks to run: %d (local images: %d)", len(tasks), len(local_images))

    stats = {"solved": 0, "unsolved": 0, "error": 0, "skip": 0, "invalid": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, t, args): t["instance_id"] for t in tasks}
        for n, fut in enumerate(as_completed(futures), 1):
            iid = futures[fut]
            try:
                outcome = fut.result()
            except Exception as exc:
                outcome = f"error ({exc})"
            key = outcome.split(" ")[0]
            stats[key if key in stats else "error"] += 1
            log.info("[%d/%d] %s -> %s | totals: %s", n, len(tasks), iid, outcome, stats)

    log.info("DONE %s", stats)


if __name__ == "__main__":
    main()
