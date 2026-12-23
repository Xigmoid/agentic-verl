"""Verify every dataset image fits the vision-token budget.

Runs the actual Qwen3.5 image processor over every stored reference image
and counts vision tokens (prod(image_grid_thw) // (merge**2)).  Fails if any
image exceeds --max-tokens (default 1536 = pixels/1024 for a 1.57M-px cap).
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

MODEL = os.getenv("V2CODE_VLM", "/sharedata/mdl/Qwen/Qwen3.5-4B")

_proc = None


def _get_proc():
    global _proc
    if _proc is None:
        from transformers import AutoImageProcessor

        _proc = AutoImageProcessor.from_pretrained(MODEL)
    return _proc


def _count_tokens(path: str) -> int:
    from PIL import Image as PILImage

    proc = _get_proc()
    with PILImage.open(path) as im:
        out = proc(images=[im.convert("RGB")], return_tensors="pt")
    grid = out["image_grid_thw"][0]
    return int(grid.prod().item() // 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    paths = []
    for split in ("train", "val"):
        df = pd.read_parquet(f"data/v2code_{split}_pool.parquet")
        paths.extend(row["ref_image"] for row in df["extra_info"])
    print(f"[verify] {len(paths)} images, budget {args.max_tokens} tokens/image")

    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        tokens = list(
            ex.map(partial(_count_tokens), paths, chunksize=16)
        )

    t = np.array(tokens)
    over = int((t > args.max_tokens).sum())
    print(f"[verify] tokens: min={t.min()} median={int(np.median(t))} "
          f"p99={int(np.percentile(t, 99))} max={t.max()}")
    print(f"[verify] over budget: {over}/{len(t)}")
    if over:
        idx = np.argsort(t)[-10:][::-1]
        for i in idx:
            print(f"  {t[i]} tokens  {paths[i]}")
        raise SystemExit(1)
    print("[verify] OK: all images within budget")


if __name__ == "__main__":
    main()
