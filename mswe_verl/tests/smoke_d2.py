"""D2 smoke: ENV0 LocalDockerSandbox + SandboxPool end-to-end on a real container.

Checks (plan §5.2 items 1-4, on the sandbox dockerd):
  1. container starts from an image, /testbed cwd works
  2. frozen exec env + BASH_ENV applied; every exec is a fresh subshell
  3. submit marker semantics (first line + rc==0)
  4. git diff pulls the patch
  5. pool: preheat concurrency, reuse-keep, cleanup

Run: python tests/smoke_d2.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mswe_verl.envs.local_docker import LocalDockerSandbox
from mswe_verl.envs.pool import PoolConfig, SandboxPool

IMAGE = "bitnami/git:latest"  # bash + git preinstalled (sweb.eval has both too)


async def setup_repo(sb: LocalDockerSandbox) -> None:
    # sweb.eval ships a git repo at /testbed — emulate that here.
    for cmd in [
        "mkdir -p /testbed",
        "cd /testbed && printf 'def f():\\n    return 1\\n' > app.py",
        "cd /testbed && git init -q && git config user.email t@t && git config user.name t",
        "cd /testbed && git add -A && git commit -qm init",
    ]:
        r = await sb.execute(cmd)
        assert r.returncode == 0, (cmd, r)


async def main() -> int:
    print("== 1. single sandbox lifecycle ==")
    sb = await LocalDockerSandbox(IMAGE, "smoke__test").start()
    print(f"container={sb.info.container_id} platform={sb.info.platform.system}/{sb.info.platform.machine}")

    r = await sb.execute("pwd && echo $PAGER $PIP_PROGRESS_BAR && python3 --version || echo no-python")
    assert r.returncode == 0 and "/testbed" in r.output, r
    assert "cat off" in r.output, f"frozen exec env missing: {r.output!r}"
    print(f"cwd+env OK: {r.output.strip()!r}")

    r2 = await sb.execute("cd / && pwd")  # non-persistent subshell
    assert "/testbed" in (await sb.execute("pwd")).output, "cwd must reset per exec"
    print("subshell isolation OK")

    r3 = await sb.execute("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && echo PATCH_TEXT")
    ok, submission = sb.is_submit(r3)
    assert ok and submission == "PATCH_TEXT\n", (ok, submission)
    r4 = await sb.execute("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; exit 3")
    assert not sb.is_submit(r4)[0], "rc!=0 must not submit"
    print("submit semantics OK")

    await setup_repo(sb)
    r5 = await sb.execute("printf 'def f():\\n    return 2\\n' > app.py")
    assert r5.returncode == 0
    diff = await sb.git_diff()
    assert "return 2" in diff, diff[:200]
    print(f"git diff OK ({len(diff)} bytes)")

    # observation rendering + platform parity
    from mswe_verl.protocol import renderer
    obs = renderer.render_observation(r.output, r.returncode)
    assert "<returncode>0</returncode>" in obs
    inst = renderer.render_instance(task="T", platform_info=sb.info.platform)
    assert sb.info.platform.system in inst
    print("renderer wiring OK")

    await sb.close()
    print("== 2. pool ==")
    pool = PoolConfig(max_concurrent=4, preheat_concurrency=3)
    from mswe_verl.envs.pool import SandboxPool as _P
    p = _P(pool)
    errs = await p.preheat(["t1", "t2", "t3"], {i: IMAGE for i in ["t1", "t2", "t3"]}, group_idx=0)
    assert not errs, errs
    assert p.live == 3, p.live
    sb1 = await p.acquire("t1", IMAGE, 0)
    assert sb1.info.instance_id == "t1"
    await p.release(sb1, keep=True)
    sb1b = await p.acquire("t1", IMAGE, 0)
    assert sb1b is sb1, "kept container must be reused"
    n = await p.cleanup_batch()
    assert n == 3 and p.live == 0, (n, p.live)
    print("pool OK")

    print("SMOKE_D2_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
