"""Visual-similarity reward signal for visual2code.

Backends (env ``V2CODE_SIM_BACKEND``):
  - "dinov2"  (default): pure-vision self-supervised embedding (facebook/dinov2-base);
              much more sensitive to structure/layout than CLIP
  - "clip"    : image-image cosine in CLIP's contrastive space

Design (evidence-based, see calibrate_reward.py):

  category                        clip    ssim
  benign render variants          0.9914  0.9934   <- should score ~1
  same-type diff-data (hacking)   0.9404  0.7256   <- must be punished
  different-type chart            0.6503  0.5955

The reward combines a semantic-embedding term with SSIM after a common
normalization: autocrop white margins; grayscale resize for SSIM; autocrop
for the embedding backend.  SSIM runs on CPU; the embedding backend also
defaults to CPU (ViT-B is ~100ms/image there) with ``V2CODE_SIM_DEVICE``
to pin it elsewhere.

    sim = SIM_EMB_W * emb' + SIM_SSIM_W * ssim
    emb' = rescale(cosine, EMB_FLOOR)   # floor ~= "unrelated images" level

  v2 anti-hack (blank-render SSIM farming): the final sim is multiplied by
  an ink guard, min(1, ink(render)/ink(ref)), where ink is the fraction of
  non-near-white pixels after autocrop.  Near-blank renders collapse to
  sim ~= 0 no matter how well their empty grid matches the reference.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# RL-generated renders can be pathologically large (matplotlib with huge
# figsize/dpi); the bomb guard would kill the rollout worker.  Sizes are
# handled downstream by normalize_image / autocrop+resize instead.
Image.MAX_IMAGE_PIXELS = None

from . import config

logger = logging.getLogger(__name__)

_EMB_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# normalization helpers
# ---------------------------------------------------------------------------


def autocrop(img: Image.Image, bg=(255, 255, 255)) -> Image.Image:
    """Trim uniform white margins so bbox_tight/dpi differences don't pollute."""
    rgb = np.asarray(img.convert("RGB"))
    mask = np.any(rgb != np.array(bg, dtype=rgb.dtype), axis=2)
    rows, cols = np.any(mask, axis=1), np.any(mask, axis=0)
    if not rows.any():
        return img
    y0, y1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    x0, x1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    return img.crop((int(x0), int(y0), int(x1), int(y1)))


def to_gray(img: Image.Image, size: int = 448) -> np.ndarray:
    arr = autocrop(img).convert("L").resize((size, size), Image.LANCZOS)
    return np.asarray(arr, dtype=np.float32)


INK_WHITE_THRESHOLD = 245.0  # pixels at/above this gray count as background


def ink_ratio(img: Image.Image, size: int = 448) -> float:
    """Fraction of non-near-white pixels on the raw (uncropped) canvas.

    "Ink" proxy: a real chart carries the plot, axes and labels; a
    blank/near-blank render carries almost none.  Autocrop must NOT be
    applied here: a degenerate render (single stray line) would crop to
    just that line and stretch to full ink, defeating the guard.  The
    raw canvas is symmetric for ref and render, and the prompt requires
    ``bbox_inches="tight"`` so style-level margin differences stay small.
    """
    gray = np.asarray(img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    return float((gray < INK_WHITE_THRESHOLD).mean())


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Global SSIM (11x11 gaussian window), pure cv2/numpy — no skimage dep."""
    import cv2

    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    mu_a, mu_b = g(a), g(b)
    sa = g(a * a) - mu_a * mu_a
    sb = g(b * b) - mu_b * mu_b
    sab = g(a * b) - mu_a * mu_b
    val = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / (
        (mu_a**2 + mu_b**2 + C1) * (sa + sb + C2)
    )
    return float(np.clip(val.mean(), -1.0, 1.0))


# ---------------------------------------------------------------------------
# embedding backend (lazy singleton per worker process)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _load_embedding_model(path: str, device: str, backend: str):
    import transformers

    with _EMB_LOCK:
        if backend == "dinov2":
            model = transformers.Dinov2Model.from_pretrained(
                path, torch_dtype=torch.float32, local_files_only=True
            )
            processor = transformers.AutoImageProcessor.from_pretrained(
                path, local_files_only=True
            )
        elif backend == "clip":
            model = transformers.CLIPModel.from_pretrained(
                path, torch_dtype=torch.float32, local_files_only=True
            )
            processor = transformers.CLIPProcessor.from_pretrained(
                path, local_files_only=True
            )
        else:
            raise ValueError(f"v2code: unknown similarity backend {backend!r}")
        model = model.to(device).eval()
    logger.info("v2code: loaded %s similarity model %s on %s", backend, path, device)
    return model, processor


@torch.inference_mode()
def _embed(model, processor, image: Image.Image, device: str, backend: str) -> torch.Tensor:
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    if backend == "dinov2":
        out = model(pixel_values=pixel_values)
        # CLS token of the last hidden state
        feats = out.last_hidden_state[:, 0]
    else:
        # CLIPModel.forward needs input_ids; the image-only path is
        # get_image_features (transformers>=5 returns a ModelOutput with the
        # projected embeds in ``pooler_output``, older versions a tensor)
        feats = model.get_image_features(pixel_values=pixel_values)
        if hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
    return torch.nn.functional.normalize(feats, dim=-1)[0]


def embedding_similarity_sync(ref_path: str | Path, render_path: str | Path) -> float:
    """Cosine similarity between image embeddings (autocropped inputs)."""
    backend = config.SIM_BACKEND
    model, processor = _load_embedding_model(config.SIM_MODEL_PATH, config.SIM_DEVICE, backend)
    device = config.SIM_DEVICE
    with Image.open(ref_path) as a, Image.open(render_path) as b:
        emb_a = _embed(model, processor, autocrop(a), device, backend)
        emb_b = _embed(model, processor, autocrop(b), device, backend)
    return float((emb_a @ emb_b).item())


# back-compat alias (older name)
def clip_similarity_sync(ref_path: str | Path, render_path: str | Path) -> float:
    return embedding_similarity_sync(ref_path, render_path)


def ssim_similarity_sync(ref_path: str | Path, render_path: str | Path) -> float:
    return ssim_gray(to_gray(Image.open(ref_path)), to_gray(Image.open(render_path)))


def combined_similarity_sync(ref_path: str | Path, render_path: str | Path) -> dict[str, float]:
    """Embedding + SSIM combined score with per-metric detail."""
    emb_raw = embedding_similarity_sync(ref_path, render_path)
    try:
        ssim = ssim_similarity_sync(ref_path, render_path)
    except Exception:  # noqa: BLE001
        logger.exception("v2code: SSIM computation failed")
        ssim = 0.0
    emb_rescaled = rescale_emb(emb_raw)
    total = config.SIM_EMB_W * emb_rescaled + config.SIM_SSIM_W * ssim
    out = {
        "emb_raw": emb_raw,
        "emb_rescaled": emb_rescaled,
        "ssim": ssim,
        "sim": float(total),
    }
    if config.INK_GUARD > 0.0:
        try:
            ref_img = Image.open(ref_path)
            render_img = Image.open(render_path)
            ink_ref = ink_ratio(ref_img)
            ink_render = ink_ratio(render_img)
            guard = min(1.0, ink_render / max(ink_ref, 1e-4))
            out["ink_ref"] = ink_ref
            out["ink_render"] = ink_render
            out["ink_guard"] = guard
            out["sim"] = float(total * config.INK_GUARD * guard)
        except Exception:  # noqa: BLE001 - guard must never crash the reward
            logger.exception("v2code: ink guard computation failed")
            out["ink_guard"] = 1.0
    return out


async def combined_similarity(ref_path: str | Path, render_path: str | Path) -> dict[str, float] | None:
    """Async wrapper; returns None when either file is missing/unreadable."""
    if not (Path(ref_path).is_file() and Path(render_path).is_file()):
        return None
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: combined_similarity_sync(ref_path, render_path))
    except Exception:  # noqa: BLE001 - reward must never crash the rollout
        logger.exception("v2code: similarity computation failed")
        return None


def rescale_emb(sim: float) -> float:
    """Map raw cosine sim through the configured floor so reward uses [0, 1].

    The floor should sit at the "unrelated images" level (measured on the
    actual data pool by calibrate_reward.py) so semantically-similar but
    wrong-content renders keep a meaningful gap from faithful reproductions.
    """
    floor = config.EMB_FLOOR
    if floor <= 0.0:
        return max(0.0, sim)
    return max(0.0, min(1.0, (sim - floor) / max(1e-6, 1.0 - floor)))


# back-compat alias
def rescale_clip(sim: float) -> float:
    return rescale_emb(sim)
