"""SWE-bench verification: patch → clean tree → eval.sh → report → 0/1.

Flow (plan §3.5):
  1. patch  = git diff (taken BEFORE any reset)
  2. reset  = git reset --hard <base_commit> && git clean -fd   (clean tree, N4-safe)
  3. write eval script (from the dataset instance's frozen eval_script) into the
     container, run it with the model patch applied
  4. log    = captured stdout; report = swebench get_eval_report(...)
  5. verdict = 1.0 iff resolved (F2P all pass && P2P none broken)

The instance dict must be the swebench-5.x shape (instance_id, image, repo, version,
FAIL_TO_PASS, PASS_TO_PASS, log_parser, eval_type, eval_script). Datasets that lack
eval_script get it synthesized in data/build_tasks.py — this module never guesses.
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Verdict:
    passed: bool
    resolved: bool = False
    patch_applied: bool = False
    tests_found: bool = False
    report: dict = field(default_factory=dict)
    error: str = ""


def _test_spec(instance: dict):
    from swebench.harness.utils import make_test_spec
    return make_test_spec(instance)


def _as_node_list(v) -> list:
    """FAIL_TO_PASS/PASS_TO_PASS may be stored as a JSON string or a list."""
    if v is None or v == "":
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return [v]
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _test_file_paths(test_nodes) -> list[str]:
    """Normalize FAIL_TO_PASS node ids into test file paths (relative to /testbed)."""
    paths = set()
    for node in test_nodes:
        if not node:
            continue
        p = str(node).split("::", 1)[0].strip()
        if p.startswith("testbed/"):
            p = p[len("testbed/"):]
        p = p.lstrip("/")
        if p and p != "." and not p.endswith("/"):
            paths.add(p)
    return sorted(paths)


async def verify(sandbox, instance: dict) -> Verdict:
    """Run verification inside `sandbox` (a LocalDockerSandbox on the episode container)."""
    try:
        spec = _test_spec(instance)
    except Exception as e:  # noqa: BLE001 — spec build failure is a verifier error
        return Verdict(passed=False, error=f"make_test_spec failed: {e}")

    base_commit = instance.get("base_commit", "")
    patch = await sandbox.git_diff()

    # 1) reset to the bug-state tree (instance-specific reset_cmd, fallback generic)
    reset_cmd = instance.get("reset_cmd") or (
        "git config --global --add safe.directory /testbed && "
        + (f"git reset --hard {base_commit} && " if base_commit else "git reset --hard && ")
        + "git clean -fdq"
    )
    r = await sandbox.execute(reset_cmd, timeout_s=180)
    if r.returncode != 0:
        return Verdict(passed=False, error=f"reset failed: {r.output[:300]}")

    # 1.2) restore the FAIL_TO_PASS test files that `Remove F2P Tests` deleted —
    # they only exist in the parent commit (HEAD~1, the Bug Patch commit), never
    # on main. Path normalization mirrors agent-lightning's restore_f2p_tests.
    f2p_paths = _test_file_paths(_as_node_list(instance.get("FAIL_TO_PASS")))
    if f2p_paths:
        quoted = " ".join("'" + p.replace("'", "'\\''") + "'" for p in f2p_paths)
        r = await sandbox.execute(f"git checkout HEAD~1 -- {quoted}", timeout_s=120)
        if r.returncode != 0:
            return Verdict(passed=False, error=f"F2P test restore failed: {r.output[:300]}")

    # 1.5) apply test patch (rebench-style: image lacks the new/updated tests;
    #      official swebench images already contain it → idempotent skip)
    test_patch = instance.get("test_patch") or ""
    if test_patch.strip():
        ok = await _docker_apply_test_patch(sandbox, test_patch)
        if not ok:
            return Verdict(passed=False, error="test patch failed to apply", report={})

    # 2) apply model patch
    if patch.strip():
        r = await _docker_apply_patch(sandbox, patch)
        if not r:
            return Verdict(passed=False, error="model patch failed to apply", report={})

    # 3) run eval script (it resets test files itself, per swebench convention)
    eval_script = spec.eval_script
    r = await _docker_run_eval_script(sandbox, eval_script, timeout_s=1800)
    log_text = r.output

    # 3.5) restore the rollout tree (verify must be idempotent — N4: repeated
    # verification on a kept container sees the same `git diff` every time)
    await sandbox.execute(reset_cmd, timeout_s=180)
    if patch.strip():
        await _docker_apply_patch(sandbox, patch)

    # 4) grade from the captured log
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(log_text)
        log_path = f.name
    try:
        report = get_eval_report(
            test_spec=spec,
            prediction={"instance_id": instance["instance_id"], "model_name_or_path": "rollout",
                        "model_patch": patch or None},
            test_log_path=log_path,
            include_tests_status=True,
        )
    finally:
        Path(log_path).unlink(missing_ok=True)

    entry = report.get(instance["instance_id"], {})
    resolved = bool(entry.get("resolved", False))
    return Verdict(
        passed=1.0 if resolved else 0.0,
        resolved=resolved,
        patch_applied=bool(entry.get("patch_successfully_applied", False)),
        tests_found=entry.get("patch_successfully_applied", False) and not entry.get("infra_failure", False),
        report={k: v for k, v in entry.items() if k not in ("tests_status",)},
    )


async def _docker_apply_patch(sandbox, patch: str) -> bool:
    """`git apply -` with the patch on stdin, executed inside the container."""
    import base64

    b64 = base64.b64encode(patch.encode("utf-8")).decode("ascii")
    # write patch via base64 to avoid quoting hell, then apply
    cmd = (
        f"printf '%s' '{b64}' | base64 -d > /tmp/model_patch.diff && "
        "git apply --whitespace=nowarn /tmp/model_patch.diff"
    )
    r = await sandbox.execute(cmd, timeout_s=120)
    if r.returncode != 0:
        logger.warning("patch apply failed: %s", r.output[:300])
        return False
    return True


async def _docker_apply_test_patch(sandbox, test_patch: str) -> bool:
    """Idempotent test-patch application (rebench-style datasets ship `test_patch`;
    official swebench images already contain it). Skip when reverse-check succeeds,
    i.e. the patch is already in the tree."""
    import base64

    b64 = base64.b64encode(test_patch.encode("utf-8")).decode("ascii")
    fwd = await sandbox.execute(
        f"printf '%s' '{b64}' | base64 -d > /tmp/test_patch.diff && "
        "git apply --check --whitespace=nowarn /tmp/test_patch.diff", timeout_s=60)
    if fwd.returncode == 0:
        r = await sandbox.execute("git apply --whitespace=nowarn /tmp/test_patch.diff", timeout_s=120)
        return r.returncode == 0
    rev = await sandbox.execute("git apply --reverse --check --whitespace=nowarn /tmp/test_patch.diff",
                                timeout_s=60)
    if rev.returncode == 0:
        return True  # already applied
    logger.warning("test patch neither applies nor is applied: %s", fwd.output[:200])
    return False


async def _docker_run_eval_script(sandbox, eval_script: str, timeout_s: int):
    """Write eval.sh into the container and execute it."""
    import base64

    script_b64 = base64.b64encode(eval_script.encode("utf-8")).decode("ascii")
    write_cmd = f"printf '%s' '{script_b64}' | base64 -d > /tmp/eval.sh && chmod +x /tmp/eval.sh"
    r = await sandbox.execute(write_cmd, timeout_s=60)
    if r.returncode != 0:
        return r
    return await sandbox.execute("bash /tmp/eval.sh", timeout_s=timeout_s)


def get_eval_report(*, test_spec, prediction: dict, test_log_path: str, include_tests_status: bool) -> dict:
    from swebench.harness.grading import get_eval_report as _ger
    return _ger(test_spec=test_spec, prediction=prediction, test_log_path=test_log_path,
                include_tests_status=include_tests_status)
