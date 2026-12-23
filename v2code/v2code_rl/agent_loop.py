"""verl AgentLoop for visual2code (看图写代码, ReAct style).

Contract with verl
------------------
* ``prompt_ids``    : system prompt + user task (reference image + instruction)
* ``response_ids``  : assistant tokens (trainable, mask 1) and observation
                      tokens (not trainable, mask 0), interleaved per round
* ``reward_score``  : ``FORMAT_SCORE * format + CLIP_SCORE * clip + penalty``
                      where ``clip`` is the best-over-rounds CLIP image-image
                      similarity between the rendered ``output.png`` and the
                      reference image

Round structure (single shared policy, no separate verifier LLM — the
"verifier" is the code environment: execution result + rendered image fed
back as the next user message):

    [system] ReAct coder prompt
    [user]   task + reference image            (from the dataset row)
    [assistant] think + ```python``` block     (mask 1)
    [user]     execution observation [+ render image]   (mask 0)
    ... until the model replies without a code block (final answer),
        or max rounds / token budgets are hit.

Multimodal bookkeeping: every image that appears in the context (reference +
fed-back renders, in order of appearance) is returned via
``multi_modal_data["images"]`` so verl can rebuild pixel values aligned with
the image placeholder tokens (``_compute_multi_modal_inputs`` re-processes
the whole decoded sequence in text order).
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

# RL-generated renders can be pathologically large (matplotlib with huge
# figsize/dpi); the bomb guard would kill the rollout worker.  Sizes are
# handled downstream by normalize_image / autocrop+resize instead.
Image.MAX_IMAGE_PIXELS = None

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)

from . import config
from .clip_reward import combined_similarity
from .code_env import CodeEnvironment
from .prompts import (
    NO_CODE_FORMAT_OBS,
    OBS_TEMPLATE,
    SYSTEM_PROMPT,
    extract_code,
    format_clip_line,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Cap per-image pixels BEFORE any processor/vllm sees them.  The Qwen3-VL
# image processor defaults to a 16.7M-pixel budget (~16k vision tokens for
# one image) which alone busts rollout.prompt_length; 1.4M pixels keeps
# every image <= ~1367 vision tokens (patch16 × 2x2 merge) even after the
# processor rounds sides up to multiples of 32.
MAX_IMAGE_PIXELS = int(os.getenv("V2CODE_MAX_IMAGE_PIXELS", "1400000"))
# RL-generated renders can be degenerate slivers (aspect >> 200) which the
# Qwen image processor's smart_resize rejects outright (limit 200); center-
# crop the long side to keep every image processor-safe.
MAX_IMAGE_ASPECT = float(os.getenv("V2CODE_MAX_IMAGE_ASPECT", "24"))


def normalize_image(
    img: Image.Image, max_pixels: int = MAX_IMAGE_PIXELS,
    max_aspect: float = MAX_IMAGE_ASPECT,
) -> Image.Image:
    """Downscale (aspect-preserving) so w*h <= max_pixels, then center-crop
    the long side if aspect ratio exceeds max_aspect."""
    w, h = img.size
    if max(w, h) > max_aspect * max(1, min(w, h)):
        if w >= h:
            w2 = max(1, int(h * max_aspect))
            x0 = (w - w2) // 2
            img = img.crop((x0, 0, x0 + w2, h))
        else:
            h2 = max(1, int(w * max_aspect))
            y0 = (h - h2) // 2
            img = img.crop((0, y0, w, y0 + h2))
        w, h = img.size
    if w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return img


def _normalize_conversation(raw) -> list[dict]:
    """Coerce dataset-row messages (numpy ndarray/void after a parquet
    roundtrip — Ray may hand back a plain list of np.void items) into plain
    list[dict] so qwen_vl_utils / chat templates see python containers.
    Also drops ``None``-valued keys that parquet struct columns inject into
    content items (e.g. ``image: None`` on text items), which would
    otherwise confuse qwen_vl_utils' type sniffing."""
    import numpy as np

    def _clean_item(it):
        if isinstance(it, np.void):
            it = dict(zip(it.dtype.names, it))
        elif isinstance(it, np.generic):
            it = it.item()
        return {k: v for k, v in dict(it).items() if v is not None}

    msgs = []
    for m in raw:
        if isinstance(m, (np.generic, np.void)):
            m = m.item()
        m = dict(m)
        content = m.get("content")
        if isinstance(content, (list, tuple, np.ndarray)):
            content = [_clean_item(it) for it in content]
        msgs.append({"role": m.get("role"), "content": content})
    return msgs


@register("v2code_agent")
class Visual2CodeAgentLoop(AgentLoopBase):
    """Multi-round coder loop: look at a reference image, write & refine code."""

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        raw_prompt = _normalize_conversation(kwargs.get("raw_prompt") or [])
        extra_info = kwargs.get("extra_info") or {}
        if not isinstance(extra_info, dict):
            extra_info = extra_info.item() if hasattr(extra_info, "item") else {}
        ref_image = str(extra_info.get("ref_image") or "")
        instruction = str(extra_info.get("task") or "")

        max_turns = int(
            self.rollout_config.multi_turn.get("max_assistant_turns", None) or config.MAX_TURNS
        )
        per_turn_max_tokens = config.PER_TURN_MAX_TOKENS
        prompt_length = int(self.rollout_config.prompt_length)
        response_length = int(self.rollout_config.response_length)
        mm_processor_kwargs = self._get_mm_processor_kwargs(None)

        request_id = f"v2code-{uuid.uuid4().hex}"
        work_dir = Path(config.WORKDIR_ROOT) / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        code_env = CodeEnvironment(work_dir)

        # ---- initial conversation: system + dataset user turn (with image) ----
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}, *list(raw_prompt)]

        multi_modal_data = await self.process_multi_modal_info(messages)
        images = [
            normalize_image(img.convert("RGB"))
            for img in (multi_modal_data.get("images") or [])
        ]
        has_image_item = any(
            isinstance(item, dict) and item.get("type") == "image"
            for msg in messages
            if isinstance(msg.get("content"), list)
            for item in msg["content"]
        )
        if has_image_item and self.processor is None:
            raise ValueError(
                "v2code_agent: the dataset row contains an image but the model has no "
                "processor (text-only checkpoint?). Use a multimodal policy, e.g. Qwen3.5."
            )

        prompt_ids = list(
            await self.apply_chat_template(
                messages, images=images or None, mm_processor_kwargs=mm_processor_kwargs
            )
        )
        init_prompt_ids = prompt_ids
        response_ids: list[int] = []
        response_mask: list[int] = []
        # ordered list of every image visible in the context (reference first,
        # then fed-back renders) — passed to vllm and returned to verl
        visible_images: list[Image.Image] = list(images)
        # semantic conversation history, kept in sync with prompt_ids; used by
        # OpenAI-compatible test adapters (see test_agent_loop_online.py)
        self.conversation: list[dict] = list(messages)

        # reward reference: extra_info.ref_image, or materialize the first
        # prompt image so the reward always has a file to compare against
        if not ref_image and images:
            ref_path = work_dir / "reference.png"
            images[0].save(ref_path)
            ref_image = str(ref_path)

        t_llm = 0.0
        t_env = 0.0
        rounds = 0
        code_turns = 0
        format_errors = 0
        failed_rounds = 0
        rounds_with_render = 0
        sims: list[dict] = []
        best_sim: dict | None = None
        last_render_path: str | None = None
        finish_reason = "step_limit"

        for round_idx in range(1, max_turns + 1):
            rounds = round_idx
            if len(prompt_ids) + per_turn_max_tokens > prompt_length:
                finish_reason = "context_overflow"
                break

            # ---- LLM turn (token-in / token-out) --------------------
            t0 = time.time()
            out = await self.server_manager.generate(
                request_id,
                prompt_ids=list(prompt_ids),
                sampling_params={**sampling_params, "max_tokens": per_turn_max_tokens},
                image_data=visible_images or None,
                mm_processor_kwargs=mm_processor_kwargs,
            )
            t_llm += time.time() - t0
            out_ids = list(out.token_ids)
            text = self.tokenizer.decode(out_ids, skip_special_tokens=True)

            response_ids.extend(out_ids)
            response_mask.extend([1] * len(out_ids))
            prompt_ids = prompt_ids + out_ids
            self.conversation.append({"role": "assistant", "content": text})

            # ---- environment turn: extract code, execute, score ----
            code = extract_code(text)
            render_path: Path | None = None
            sim: float | None = None
            if not code:
                if rounds_with_render > 0:
                    finish_reason = "final_answer"
                    break
                format_errors += 1
                obs_text = NO_CODE_FORMAT_OBS
            else:
                code_turns += 1
                t0 = time.time()
                result = await code_env.execute(code, round_idx)
                t_env += time.time() - t0
                if not result.success:
                    failed_rounds += 1
                obs_text = result.describe()

                if result.success and result.render_path is not None:
                    rounds_with_render += 1
                    if ref_image and Path(ref_image).is_file():
                        sim_detail = await combined_similarity(ref_image, result.render_path)
                        if sim_detail is not None:
                            sims.append(sim_detail)
                            if best_sim is None or sim_detail["sim"] > best_sim["sim"]:
                                best_sim = sim_detail
                    last_render_path = result.render_path
                    if config.FEEDBACK_IMAGE:
                        render_path = result.render_path

            # observation -> user turn (+ next turn's generation prompt)
            content_items: list[dict] = []
            if render_path is not None:
                content_items.append({"type": "image", "image": f"file://{render_path}"})
            content_items.append(
                {
                    "type": "text",
                    "text": OBS_TEMPLATE.format(
                        round=round_idx,
                        observation=obs_text,
                        clip_line=format_clip_line(sims[-1] if sims else None)
                        if config.SHOW_CLIP_IN_OBS
                        else "",
                    ),
                }
            )
            obs_messages: list[dict] = [{"role": "user", "content": content_items}]

            obs_images: list[Image.Image] = []
            if render_path is not None:
                try:
                    with Image.open(render_path) as img:
                        obs_images.append(normalize_image(img.convert("RGB")))
                except Exception:
                    # corrupt/unsupported render: drop image feedback, keep text obs
                    render_path = None
                visible_images.extend(obs_images)

            obs_ids = list(
                await self.apply_chat_template(
                    obs_messages,
                    images=obs_images or None,
                    mm_processor_kwargs=mm_processor_kwargs,
                    remove_system_prompt=True,
                )
            )
            response_ids.extend(obs_ids)
            response_mask.extend([0] * len(obs_ids))
            prompt_ids = prompt_ids + obs_ids
            self.conversation.append(obs_messages[0])

            if len(response_ids) + per_turn_max_tokens > response_length:
                finish_reason = "response_budget"
                break

        # ---- reward ------------------------------------------------------
        # similarity is scored on the LAST round: if the final round's code
        # fails to run, fall back to the most recent round that executed
        # successfully; if no round ever succeeded (e.g. round 1 crashed),
        # the reward is zeroed out.
        last_sim = sims[-1] if sims else None
        denom = code_turns + format_errors
        format_score = (code_turns / denom) if denom > 0 else 0.0
        sim_score = last_sim["sim"] if last_sim is not None else 0.0
        if sims:
            reward = config.FORMAT_SCORE * format_score + config.CLIP_SCORE * sim_score
        else:
            # never produced one successful render -> zero reward
            reward = 0.0
            format_score = 0.0
        if config.EXEC_PENALTY:
            reward += config.EXEC_PENALTY * min(failed_rounds, 3)

        # ---- val-time LLM judge (observability only, never the reward) ----
        # reviews the final render against the reference; blank/wrong-content
        # pathologies are logged immediately with image evidence
        judge_detail = None
        is_val = bool(kwargs.get("__validate__", False))
        if (
            (is_val or not config.JUDGE_VAL_ONLY)
            and config.JUDGE_ENABLE
            and last_render_path
            and ref_image
            and Path(ref_image).is_file()
        ):
            from . import llm_judge

            judge_detail = await llm_judge.judge_render(
                ref_image,
                last_render_path,
                instruction,
                step=int(kwargs.get("__global_steps__", -1)),
                case_id=str(kwargs.get("uid") or kwargs.get("index") or Path(work_dir).name),
                reward=float(reward),
                sim=sim_score,
            )

        extra = {
            "task": instruction,
            "ref_image": ref_image,
            "work_dir": str(work_dir),
            "v2code_rounds": rounds,
            "v2code_code_turns": code_turns,
            "v2code_format_errors": format_errors,
            "v2code_failed_rounds": failed_rounds,
            "v2code_rounds_with_render": rounds_with_render,
            "v2code_best_sim": best_sim,
            "v2code_last_sim": last_sim,
            "v2code_sims": sims,
            "v2code_format_score": format_score,
            "v2code_judge": judge_detail,
            "v2code_finish_reason": finish_reason,
            "reward_breakdown": {
                "format": config.FORMAT_SCORE * format_score,
                "sim": config.CLIP_SCORE * sim_score,
                "exec_penalty": config.EXEC_PENALTY * min(failed_rounds, 3)
                if config.EXEC_PENALTY
                else 0.0,
                "total": float(reward),
            },
        }

        # hard truncate: verl pads responses to rollout.response_length and
        # torch.cat() would fail on ragged tensors
        response_ids = response_ids[:response_length]
        response_mask = response_mask[:response_length]

        metrics = AgentLoopMetrics(
            generate_sequences=round(t_llm, 4),
            tool_calls=round(t_env, 4),
            compute_score=0.0,
            num_preempted=-1,
        )
        return AgentLoopOutput(
            prompt_ids=list(init_prompt_ids),
            response_ids=response_ids,
            response_mask=response_mask,
            reward_score=float(reward),
            num_turns=rounds,
            metrics=metrics,
            multi_modal_data={"images": visible_images} if visible_images else None,
            mm_processor_kwargs=mm_processor_kwargs or None,
            extra_fields=extra,
        )
