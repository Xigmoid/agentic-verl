#!/usr/bin/env python
"""Build the visual2code (image-to-code reproduction) train/val parquet.

Each task: a chart specification -> rendered reference image (deterministic
seed) + instruction text.  The parquet rows follow verl's RLHFDataset
convention and are ready for the multi-task setup discussed for this repo:

  prompt      : [user] [{'image': file://ref.png}, {'text': instruction}]
  extra_info  : {'ref_image': ..., 'task': ..., 'index': ...}
  data_source : 'v2code'
  agent_name  : 'v2code_agent'   (per-sample loop routing, see
                                 verl/experimental/agent_loop/agent_loop.py)
  reward_model: {'style': 'rule'} (reward is computed inside the loop)

    python preprocess_v2code.py --train-size 64 --val-size 8 --seed 0
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2code_rl.prompts import SYSTEM_PROMPT  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

INSTRUCTION = (
    "请复现这张参考图：编写 Python 代码（matplotlib）生成一幅与参考图高度一致的图像，"
    "并把渲染结果保存为 output.png。图表类型：{chart_type}。"
)

IMAGE_POOL_INSTRUCTION = (
    "请复现这张参考图：编写 Python 代码（matplotlib），生成一幅与参考图高度一致的图像，"
    "并把渲染结果保存为 output.png。请尽量还原图中的数据、布局、颜色、标题、图例等细节；"
    "数值未知时可按视觉比例合理估计。（图与数据集 “{dataset}” 的可视化相关）"
)

# ---------------------------------------------------------------------------
# chart spec generators: (name, code_template with {rng} formatting)
# Each spec renders deterministically from its own numpy RandomState.
# ---------------------------------------------------------------------------


def _palette(rng: np.random.RandomState) -> list[str]:
    palettes = [
        ["#4C72B0", "#DD8452", "#55A868", "#C44E52"],
        ["steelblue", "darkorange", "seagreen", "crimson"],
        ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"],
        ["mediumpurple", "goldenrod", "teal", "salmon"],
    ]
    return palettes[rng.randint(len(palettes))]


def spec_line(rng: np.random.RandomState) -> tuple[str, str]:
    c = _palette(rng)[0]
    n = int(rng.randint(8, 16))
    x = np.arange(n)
    y = np.round(rng.uniform(0, 100, n), 1)
    marker = str(rng.choice(["o", "s", "^", "D"]))
    return "折线图", f'''
rng = np.random.RandomState({int(rng.randint(0, 2**31 - 1))})
x = np.arange({n})
y = {list(y)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, y, marker="{marker}", color="{c}", linewidth=2)
ax.set_title("Trend {rng.randint(1, 99):02d}")
ax.set_xlabel("step")
ax.set_ylabel("value")
ax.grid(True, linestyle="--", alpha=0.5)
'''


def spec_bar(rng: np.random.RandomState) -> tuple[str, str]:
    c = _palette(rng)[0]
    cats = list("ABCD")[: int(rng.randint(3, 5))]
    vals = np.round(rng.uniform(1, 10, len(cats)), 1)
    return "柱状图", f'''
cats = {cats}
vals = {list(vals)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(cats, vals, color="{c}")
ax.set_title("Scores {rng.randint(1, 99):02d}")
ax.set_xlabel("category")
ax.set_ylabel("score")
ax.grid(True, axis="y", alpha=0.4)
'''


def spec_grouped_bar(rng: np.random.RandomState) -> tuple[str, str]:
    colors = _palette(rng)
    cats = list("WXYZ")[: int(rng.randint(3, 5))]
    v1 = np.round(rng.uniform(1, 9, len(cats)), 1)
    v2 = np.round(rng.uniform(1, 9, len(cats)), 1)
    return "分组柱状图", f'''
import numpy as np
cats = {cats}
v1 = {list(v1)}
v2 = {list(v2)}
x = np.arange(len(cats)); w = 0.35
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(x - w / 2, v1, w, label="group A", color="{colors[0]}")
ax.bar(x + w / 2, v2, w, label="group B", color="{colors[1]}")
ax.set_xticks(x); ax.set_xticklabels(cats)
ax.set_title("Comparison {rng.randint(1, 99):02d}")
ax.set_xlabel("category"); ax.set_ylabel("value")
ax.legend(); ax.grid(True, axis="y", alpha=0.4)
'''


def spec_scatter(rng: np.random.RandomState) -> tuple[str, str]:
    colors = _palette(rng)
    n = int(rng.randint(30, 60))
    x = np.round(rng.uniform(0, 10, n), 2)
    y = np.round(0.8 * x + rng.normal(0, 1.2, n), 2)
    return "散点图", f'''
x = {list(x)}
y = {list(y)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(x, y, s=28, color="{colors[0]}", alpha=0.8, edgecolors="k", linewidths=0.4)
ax.set_title("Scatter {rng.randint(1, 99):02d}")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.grid(True, alpha=0.4)
'''


def spec_pie(rng: np.random.RandomState) -> tuple[str, str]:
    colors = _palette(rng)
    labels = ["alpha", "beta", "gamma", "delta"][: int(rng.randint(3, 5))]
    sizes = np.round(rng.uniform(1, 9, len(labels)), 1)
    sizes = (sizes / sizes.sum() * 100).round(1)
    return "饼图", f'''
labels = {labels}
sizes = {list(sizes)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.pie(sizes, labels=labels, autopct="%.1f%%", startangle=90,
       colors={colors[: len(labels)]})
ax.set_title("Share {rng.randint(1, 99):02d}")
ax.axis("equal")
'''


def spec_hist(rng: np.random.RandomState) -> tuple[str, str]:
    c = _palette(rng)[0]
    n = int(rng.randint(200, 500))
    data = np.round(rng.normal(rng.uniform(-2, 2), rng.uniform(0.8, 2.0), n), 2)
    bins = int(rng.randint(10, 20))
    return "直方图", f'''
data = {list(data)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(data, bins={bins}, color="{c}", edgecolor="white")
ax.set_title("Distribution {rng.randint(1, 99):02d}")
ax.set_xlabel("value"); ax.set_ylabel("count")
ax.grid(True, axis="y", alpha=0.4)
'''


def spec_two_subplots(rng: np.random.RandomState) -> tuple[str, str]:
    colors = _palette(rng)
    n = int(rng.randint(6, 12))
    y1 = np.round(rng.uniform(0, 10, n), 1)
    y2 = np.round(rng.uniform(0, 10, n), 1)
    return "双子图", f'''
import numpy as np
y1 = {list(y1)}
y2 = {list(y2)}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
axes[0].plot(np.arange(len(y1)), y1, marker="o", color="{colors[0]}")
axes[0].set_title("Series 1"); axes[0].set_xlabel("t"); axes[0].grid(alpha=0.4)
axes[1].bar(np.arange(len(y2)), y2, color="{colors[1]}")
axes[1].set_title("Series 2"); axes[1].set_xlabel("t"); axes[1].grid(axis="y", alpha=0.4)
fig.suptitle("Panel {rng.randint(1, 99):02d}")
fig.tight_layout()
'''


def spec_area(rng: np.random.RandomState) -> tuple[str, str]:
    c = _palette(rng)[0]
    n = int(rng.randint(10, 20))
    y = np.round(np.abs(rng.normal(5, 2, n)).cumsum(), 1)
    return "面积图", f'''
y = {list(y)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.fill_between(np.arange(len(y)), y, color="{c}", alpha=0.45)
ax.plot(np.arange(len(y)), y, color="{c}")
ax.set_title("Growth {rng.randint(1, 99):02d}")
ax.set_xlabel("week"); ax.set_ylabel("cumulative")
ax.grid(True, alpha=0.4)
'''


SPECS = [
    spec_line,
    spec_bar,
    spec_grouped_bar,
    spec_scatter,
    spec_pie,
    spec_hist,
    spec_two_subplots,
    spec_area,
]

HEADER = '''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
'''


def render_reference(code_body: str, out_png: Path) -> None:
    """Render a chart spec in an isolated temp dir, then move to out_png."""
    import subprocess
    import tempfile

    out_png.parent.mkdir(parents=True, exist_ok=True)
    script = HEADER + code_body + f'\nplt.savefig("output.png", dpi=150, bbox_inches="tight")\n'
    with tempfile.TemporaryDirectory(prefix="v2code_render_") as tmp:
        tmp_py = Path(tmp) / "_render.py"
        tmp_py.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(tmp_py)],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )
        if proc.returncode != 0 or not (Path(tmp) / "output.png").is_file():
            raise RuntimeError(f"reference render failed: {proc.stderr[-500:]}")
        shutil.move(str(Path(tmp) / "output.png"), str(out_png))


def _materialize(src: Path, ref_png: Path, max_pixels: int) -> bool:
    """Aspect-preserving downscale to <= max_pixels so every stored reference
    fits the vision-token budget (~1536 tokens @ patch16 x 2x2 merge)."""
    if ref_png.is_file():
        return True
    try:
        with Image.open(src) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        rgb.save(ref_png)
        return True
    except Exception as e:
        print(f"[v2code] skip unreadable {src.name}: {e}")
        return False


def _pool_row(src: Path, name: str, i: int, img_dir: Path, max_pixels: int) -> dict:
    dataset_hint = src.name.split("_")[1] if len(src.stem.split("_")) > 1 else ""
    instruction = IMAGE_POOL_INSTRUCTION.format(dataset=dataset_hint)
    task_id = f"{name}_{i:04d}"
    ref_png = img_dir / f"{task_id}.png"
    _materialize(src, ref_png, max_pixels)
    return _make_row(ref_png, instruction, i, task_id, meta=dataset_hint or "pool")


MAX_ASPECT = 20.0  # drop degenerate sliver charts (e.g. 1946 x 5.2M px)


def _materialize_job(t: tuple[Path, Path], max_pixels: int = 1400000) -> bool:
    return _materialize(t[0], t[1], max_pixels)


def build_pool_splits(seed: int, image_root: Path, max_pixels: int,
                      val_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full-pool 8:2 train/test split of the vis2code images.

    Layout: data/images/{train,val}_{id}.png.  Sanitization (header-only
    scan, no full decode): drop unreadable files and degenerate aspect
    ratios (> MAX_ASPECT); every kept image is normalized (downscaled) to
    <= `max_pixels` on copy.
    """
    img_dir = DATA_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    # real visualization images from the vis2code pool (no ground-truth
    # code; the reference image IS the task spec).  Filename convention:
    # {kaggle_user}_{dataset}_generated_plot_middle.png -> dataset hint.
    all_images = sorted(
        p for pat in ("*.png", "*.jpg") for p in image_root.glob(pat)
    )
    kept = []
    n_bad, n_aspect = 0, 0
    for p in all_images:
        try:
            with Image.open(p) as im:  # header only: w/h without decode
                w, h = im.size
        except Exception:
            n_bad += 1
            continue
        if max(w, h) / max(1, min(w, h)) > MAX_ASPECT:
            n_bad += 1
            n_aspect += 1
            continue
        kept.append(p)
    print(
        f"[v2code] pool {len(all_images)} images -> kept {len(kept)}, "
        f"dropped {n_bad} (unreadable {n_bad - n_aspect}, aspect>{MAX_ASPECT:g} {n_aspect}); "
        f"all kept images normalized to <= {max_pixels} px"
    )

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(kept))
    n_val = max(1, int(round(len(order) * val_ratio)))
    val_ids = order[:n_val]
    train_ids = order[n_val:]

    def assignments(ids, name):
        return [
            (kept[int(i)], img_dir / f"{name}_{j:04d}.png")
            for j, i in enumerate(ids)
        ]

    def build_rows(jobs, name):
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial

        with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
            ok = [
                (src, ref_png)
                for (src, ref_png), success in zip(
                    jobs,
                    ex.map(partial(_materialize_job, max_pixels=max_pixels),
                           jobs, chunksize=32),
                )
                if success
            ]
        rows = []
        for j, (src, ref_png) in enumerate(ok):
            # renumber survivors so ids stay contiguous
            final_png = img_dir / f"{name}_{j:04d}.png"
            if final_png != ref_png:
                ref_png.rename(final_png)
            dataset_hint = src.name.split("_")[1] if len(src.stem.split("_")) > 1 else ""
            instruction = IMAGE_POOL_INSTRUCTION.format(dataset=dataset_hint)
            task_id = f"{name}_{j:04d}"
            rows.append(_make_row(final_png, instruction, j, task_id,
                                  meta=dataset_hint or "pool"))
        return pd.DataFrame(rows)

    train = build_rows(assignments(train_ids, "train"), "train")
    val = build_rows(assignments(val_ids, "val"), "val")
    return train, val


def build_split(name: str, size: int, seed: int, source: str = "spec",
                image_root: Path | None = None, max_pixels: int = 1400000) -> pd.DataFrame:
    """spec mode: generate matplotlib tasks.  Layout: data/images/{name}_{id}.png."""
    rng = np.random.RandomState(seed)
    rows = []
    img_dir = DATA_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if source == "v2code-images":
        kept = []
        for p in sorted(image_root.glob("*.png")):
            try:
                with Image.open(p) as im:
                    if im.size[0] * im.size[1] <= max_pixels:
                        kept.append(p)
            except Exception:
                continue
        if len(kept) < size:
            raise ValueError(f"image pool has {len(kept)} usable < {size} requested")
        pool = [kept[int(i)] for i in rng.choice(len(kept), size=size, replace=False)]
        for i, src in enumerate(pool):
            rows.append(_pool_row(src, name, i, img_dir, max_pixels))
        return pd.DataFrame(rows)

    for i in range(size):
        spec_fn = SPECS[i % len(SPECS)]
        chart_type, code_body = spec_fn(rng)
        task_id = f"{name}_{i:04d}"
        ref_png = img_dir / f"{task_id}.png"
        render_reference(code_body, ref_png)

        instruction = INSTRUCTION.format(chart_type=chart_type)
        rows.append(_make_row(ref_png, instruction, i, task_id, meta=chart_type))
    return pd.DataFrame(rows)


def _make_row(ref_png: Path, instruction: str, i: int, task_id: str, meta: str) -> dict:
    return {
        "data_source": "v2code",
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{ref_png}"},
                    {"type": "text", "text": instruction},
                ],
            }
        ],
        "ability": "visual2code",
        "reward_model": {"style": "rule", "ground_truth": {"ref_image": str(ref_png)}},
        "extra_info": {
            "ref_image": str(ref_png),
            "task": instruction,
            "index": i,
            "task_id": task_id,
            "chart_type": meta,
        },
        "agent_name": "v2code_agent",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-size", type=int, default=64, help="spec mode only")
    ap.add_argument("--val-size", type=int, default=8, help="spec mode only")
    ap.add_argument("--val-ratio", type=float, default=0.2,
                    help="v2code-images mode: test fraction of the pool (8:2 -> 0.2)")
    ap.add_argument("--max-pixels", type=int, default=1400000,
                    help="normalize stored images to w*h <= this (~1536 vision tokens after 32px rounding)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", choices=["spec", "v2code-images"], default="spec",
                    help="spec: generate matplotlib tasks; v2code-images: split "
                         "real visualization images from --image-root (default 8:2)")
    ap.add_argument("--image-root", type=Path,
                    default=Path("/sharedata/djx_oss/vis2code_images"))
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # trusted local data; some pool images exceed PIL's bomb guard (up to 142M px)
    Image.MAX_IMAGE_PIXELS = None
    if args.source == "v2code-images":
        train, val = build_pool_splits(
            args.seed, args.image_root, args.max_pixels, args.val_ratio
        )
    else:
        train = build_split("train", args.train_size, args.seed, args.source,
                            args.image_root, args.max_pixels)
        val = build_split("val", args.val_size, args.seed + 1, args.source,
                          args.image_root, args.max_pixels)

    suffix = "" if args.source == "spec" else "_pool"
    train_path = DATA_DIR / f"v2code_train{suffix}.parquet"
    val_path = DATA_DIR / f"v2code_val{suffix}.parquet"
    train.to_parquet(train_path)
    val.to_parquet(val_path)
    print(f"[v2code] train {len(train)} -> {train_path}")
    print(f"[v2code] val   {len(val)} -> {val_path}")
    print(f"[v2code] reference images under {DATA_DIR / 'images'}")


if __name__ == "__main__":
    main()
