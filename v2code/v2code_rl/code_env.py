"""Sandboxed execution of model-generated plotting code.

Each episode gets its own workspace directory.  Generated code runs as a
subprocess with a wall-clock timeout, ``matplotlib.use("Agg")`` forced via
``MPLBACKEND`` and a per-episode ``TMPDIR`` (fast_downward-style temp
isolation, see alfworld/scripts/run_grpo.sh notes about the full root filesystem).

The subprocess is the training env's own python (``V2CODE_PYTHON_BIN``), so
matplotlib/numpy/PIL are guaranteed present; no network egress is attempted
beyond what a library does implicitly (the prompt forbids it, and RL rollouts
run on workers without proxies).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import time
from pathlib import Path
from typing import Any

from PIL import Image

from . import config
from .prompts import OUTPUT_IMAGE_NAME

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".svg"}


class ExecutionResult:
    __slots__ = (
        "phase",  # compile | run | timeout
        "success",
        "exit_code",
        "stdout",
        "error",
        "duration_seconds",
        "render_path",  # Path | None
        "render_snapshot",  # per-round copy for trajectory inspection
        "started_at",
    )

    def __init__(self) -> None:
        self.phase = "run"
        self.success = False
        self.exit_code: int | None = None
        self.stdout = ""
        self.error = ""
        self.duration_seconds = 0.0
        self.render_path: Path | None = None
        self.render_snapshot: Path | None = None
        self.started_at = 0.0

    def describe(self) -> str:
        if self.phase == "compile":
            return f"编译失败：\n{self.error}"
        if self.phase == "timeout":
            return f"执行超时（>{config.EXEC_TIMEOUT}s 被终止）"
        if not self.success:
            return f"执行失败（exit code {self.exit_code}）：\n{self.error}"
        rendered = self.render_path.name if self.render_path else "（未找到渲染图片）"
        return (
            f"执行成功（耗时 {self.duration_seconds:.1f}s）\n"
            f"stdout：\n{self.stdout or '（无输出）'}\n"
            f"渲染图片：{rendered}"
        )


def _image_files(directory: Path) -> set[str]:
    return {
        p.name
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


class CodeEnvironment:
    """One workspace per episode; execute() runs code, collect_render() finds the image."""

    def __init__(self, work_dir: Path | str) -> None:
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    async def execute(self, code: str, round_idx: int) -> ExecutionResult:
        code_file = self.work_dir / f"code_round_{round_idx}.py"
        result = ExecutionResult()
        result.started_at = time.time()
        files_before = _image_files(self.work_dir)

        code_file.write_text(code, encoding="utf-8")
        try:
            compile(code, str(code_file), "exec")
        except (SyntaxError, ValueError) as ex:
            result.phase = "compile"
            result.error = f"{type(ex).__name__}: {ex}"
            return result

        env = {
            **os.environ,
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(self.work_dir),
            "HF_HUB_OFFLINE": "1",
        }
        proc = await asyncio.create_subprocess_exec(
            config.PYTHON_BIN,
            str(code_file),
            cwd=str(self.work_dir),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=config.EXEC_TIMEOUT)
        except asyncio.TimeoutError:
            # kill the whole process group (matplotlib can leave children)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            result.phase = "timeout"
            result.duration_seconds = time.time() - result.started_at
            return result

        result.duration_seconds = time.time() - result.started_at
        result.exit_code = proc.returncode
        result.stdout = (stdout_b or b"").decode("utf-8", errors="replace")[-config.MAX_OBS_CHARS:]
        if proc.returncode != 0:
            result.error = (stderr_b or b"unknown error").decode("utf-8", errors="replace")[
                -config.MAX_OBS_CHARS:
            ]
            return result

        result.success = True
        result.render_path = self._collect_render(files_before)
        if result.render_path is not None and not self._is_valid_image(result.render_path):
            # exit code 0 but the render is corrupt/empty (e.g. killed
            # mid-savefig): treat as a failed execution so neither the
            # reward nor the image feedback touches it
            result.success = False
            result.phase = "render"
            result.error = "渲染文件无效（损坏/空文件），未能产出可用图像"
            result.render_path = None
        if result.render_path is not None:
            # per-round snapshot for trajectory inspection/debugging
            snap = self.work_dir / f"render_round_{round_idx}.png"
            try:
                shutil.copyfile(result.render_path, snap)
                result.render_snapshot = snap
            except OSError:
                pass
        return result

    @staticmethod
    def _is_valid_image(path) -> bool:
        try:
            with Image.open(path) as im:
                im.verify()  # full header/payload integrity check
            return True
        except Exception:
            return False

    def _collect_render(self, files_before: set[str]) -> Path | None:
        """Prefer the mandated output.png; fall back to newest new image file."""
        preferred = self.work_dir / OUTPUT_IMAGE_NAME
        if preferred.is_file():
            return preferred
        candidates = [
            self.work_dir / name
            for name in _image_files(self.work_dir) - files_before
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime)


def describe_observation(result: ExecutionResult) -> str:
    return result.describe()
