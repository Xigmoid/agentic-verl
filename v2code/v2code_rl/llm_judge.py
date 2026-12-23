"""Val-time LLM judge for visual2code renders.

A Qwen VL model (served via vLLM, OpenAI-compatible endpoint) reviews each
validation render against its reference image and returns a strict-JSON
verdict.  This is pure observability: the verdict NEVER touches the reward.
Its purpose is catching reward-hacking pathologies (blank/near-blank renders,
wrong chart type, missing content) as soon as they appear during training.

Every judged case is appended to ``<JUDGE_LOG_DIR>/step{N}.jsonl``
immediately after its verdict arrives; severe cases additionally get their
render + reference copied to ``<JUDGE_LOG_DIR>/step{N}/`` as evidence.

Failure policy: judge errors are logged and returned as ``{"quality":
"error", ...}`` -- they must never break a rollout or a val pass.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import shutil
import time
from pathlib import Path

import httpx
from PIL import Image

from . import config

logger = logging.getLogger(__name__)

_semaphore: asyncio.Semaphore | None = None


def _get_semaphore() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(config.JUDGE_CONCURRENCY)
    return _semaphore


JUDGE_SYSTEM = (
    "You are a strict chart-reproduction reviewer. Compare the RENDER (second "
    "image) against the REFERENCE chart (first image) and decide whether the "
    "render faithfully reproduces the reference. Reply with ONLY a JSON object."
)

JUDGE_PROMPT = """Compare the two images. Image 1 is the REFERENCE chart. Image 2 is the RENDER produced from generated plotting code.

Judge the render:
- blank: the render is empty / near-empty / essentially a white canvas (a stray line or axis only also counts as blank)
- wrong_chart_type: it draws a fundamentally different chart type than the reference (e.g. bars vs line)
- major_missing: it attempts the right chart but is missing key content (data series, axes, legend, labels) or is unreadable

Respond with ONLY this JSON (no markdown fence):
{"blank": <bool>, "wrong_chart_type": <bool>, "major_missing": <bool>, "quality": "good"|"partial"|"severe", "reason": "<=40 chars"}"""

SEVERE_REASONS = {"blank", "wrong_chart_type", "major_missing"}


def _data_uri(img_path: str | Path, max_side: int = 896) -> str:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _parse_verdict(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON in judge reply: {text[:120]}")
    obj = json.loads(text[start : end + 1])
    return {
        "blank": bool(obj.get("blank", False)),
        "wrong_chart_type": bool(obj.get("wrong_chart_type", False)),
        "major_missing": bool(obj.get("major_missing", False)),
        "quality": str(obj.get("quality", "severe")).lower(),
        "reason": str(obj.get("reason", ""))[:120],
    }


def is_severe(verdict: dict) -> bool:
    if verdict.get("quality") == "severe":
        return True
    return any(bool(verdict.get(k)) for k in SEVERE_REASONS)


def _append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _save_evidence(step_dir: Path, case_id: str, ref_path: str, render_path: str) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    for src, tag in ((ref_path, "reference"), (render_path, "render")):
        if src and Path(src).is_file():
            dst = step_dir / f"{case_id}_{tag}.png"
            if not dst.exists():
                try:
                    shutil.copyfile(src, dst)
                except OSError:
                    logger.exception("v2code judge: failed to copy evidence %s", src)


async def judge_render(
    ref_path: str | Path,
    render_path: str | Path,
    instruction: str,
    *,
    step: int,
    case_id: str,
    reward: float | None = None,
    sim: float | None = None,
) -> dict | None:
    """Judge one (reference, render) pair.  Never raises; returns the verdict dict."""
    if not (Path(ref_path).is_file() and Path(render_path).is_file()):
        return None
    jsonl_path = Path(config.JUDGE_LOG_DIR) / f"step{step:04d}.jsonl"
    started = time.time()
    verdict: dict | None = None
    try:
        async with _get_semaphore():
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _data_uri(ref_path)}},
                        {"type": "image_url", "image_url": {"url": _data_uri(render_path)}},
                        {"type": "text", "text": JUDGE_PROMPT},
                    ],
                },
            ]
            payload = {
                "model": config.JUDGE_MODEL,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 256,
            }
            last_err = None
            for attempt in range(2):
                try:
                    async with httpx.AsyncClient(timeout=config.JUDGE_TIMEOUT) as client:
                        resp = await client.post(
                            f"{config.JUDGE_BASE_URL}/chat/completions",
                            json=payload,
                            headers={"Authorization": f"Bearer {config.JUDGE_API_KEY}"},
                        )
                        resp.raise_for_status()
                        reply = resp.json()["choices"][0]["message"]["content"]
                    verdict = _parse_verdict(reply)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    logger.warning("v2code judge attempt %d failed: %s", attempt, exc)
            if verdict is None:
                verdict = {"quality": "error", "reason": str(last_err)[:120]}
    except Exception as exc:  # noqa: BLE001 - judging must never break a rollout
        logger.exception("v2code judge crashed")
        verdict = {"quality": "error", "reason": str(exc)[:120]}

    verdict.update(
        {
            "step": step,
            "case_id": case_id,
            "reward": reward,
            "sim": sim,
            "ref": str(ref_path),
            "render": str(render_path),
            "judge_latency_s": round(time.time() - started, 2),
        }
    )
    try:
        _append_record(jsonl_path, verdict)
        if is_severe(verdict):
            _save_evidence(Path(config.JUDGE_LOG_DIR) / f"step{step:04d}", case_id, str(ref_path), str(render_path))
    except Exception:  # noqa: BLE001
        logger.exception("v2code judge: failed to persist record")
    return verdict
