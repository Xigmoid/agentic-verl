#!/usr/bin/env python
"""Calibrate image-similarity metrics on the V2Code-Images pool (unlabeled).

Categories:
  A. self                     -> sanity ~1
  B. benign render variants   -> same image, margins/scale/compression noise
  C. nearest-neighbor distr.  -> semantically closest other images in the
                                 pool (NN by each metric itself, k=3) — the
                                 "wrong reproduction" risk band
  D. random pairs             -> unrelated images, defines the floor

Reported per metric (clip / dinov2 / ssim): mean±std per category, the
B-vs-C gap (hacking discrimination), and the B-vs-D gap (usable range).
Outputs suggested EMB_FLOOR (mean of D) per embedding backend.

    python calibrate_reward.py [--n-pool 200] [--n-anchor 30]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2code_rl import config  # noqa: E402
from v2code_rl.clip_reward import (  # noqa: E402
    _embed,
    autocrop,
    embedding_similarity_sync,
    ssim_similarity_sync,
    _load_embedding_model,
)

import torch  # noqa: E402

IMG_ROOT = Path("/sharedata/djx_oss/vis2code_images")


def variant_paths(ref: Path) -> dict[str, Path]:
    img = Image.open(ref)
    w, h = img.size
    out = {}
    p = Image.new("RGB", (w + 60, h + 60), "white")
    p.paste(img, (30, 30))
    out["pad"] = p
    out["scale"] = img.resize((int(w * 0.9), int(h * 0.9)), Image.BILINEAR)
    out["quant"] = img.convert("RGB").quantize(colors=256).convert("RGB")
    q = Path("/tmp/opencode")
    return {k: (pth := q / f"{ref.stem}_{k}.png") and (v.save(pth), pth)[1] for k, v in out.items()}


@torch.inference_mode()
def embed_batch(paths: list[Path], backend: str) -> np.ndarray:
    model, processor = _load_embedding_model(config.SIM_MODEL_PATH, config.SIM_DEVICE, backend)
    device = config.SIM_DEVICE
    feats = []
    for p in paths:
        with Image.open(p) as im:
            feats.append(
                _embed(model, processor, autocrop(im), device, backend).cpu().numpy()
            )
    return np.stack(feats)


def pairwise(feats: np.ndarray, i: int, j: int) -> float:
    return float(feats[i] @ feats[j])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pool", type=int, default=200)
    ap.add_argument("--n-anchor", type=int, default=30)
    ap.add_argument("--k-nn", type=int, default=3)
    args = ap.parse_args()

    rng = random.Random(7)
    pool = sorted(p for pat in ("*.png", "*.jpg") for p in IMG_ROOT.glob(pat))
    rng.shuffle(pool)
    pool = pool[: args.n_pool]
    print(f"pool: {len(pool)} images from {IMG_ROOT}")

    # ---- embeddings for both backends over the pool ----
    backends = ["dinov2", "clip"]
    feats = {}
    for b in backends:
        config.SIM_BACKEND = b
        config.SIM_MODEL_PATH = (
            "facebook/dinov2-base" if b == "dinov2" else "openai/clip-vit-base-patch32"
        )
        feats[b] = embed_batch(pool, b)
        print(f"embedded pool with {b}")

    PATHS = {"dinov2": "facebook/dinov2-base", "clip": "openai/clip-vit-base-patch32"}

    # ---- category C: per-metric nearest neighbors among anchors ----
    anchors = rng.sample(range(len(pool)), min(args.n_anchor, len(pool)))
    nn_pairs = {b: [] for b in backends}
    for b in backends:
        F = feats[b]
        for i in anchors:
            sims = F @ F[i]
            sims[i] = -9
            for j in np.argsort(-sims)[: args.k_nn]:
                nn_pairs[b].append((i, int(j)))

    # ---- category B: benign variants ----
    var_pairs = []
    for i in anchors[:12]:
        for k, vp in variant_paths(pool[i]).items():
            _ = k
            var_pairs.append((i, pool.index(vp) if vp in pool else None))
    # variants aren't in the pool — score them directly instead
    var_scores = {b: [] for b in backends}
    ssim_var, ssim_nn, ssim_rand = [], [], []

    def emb_pair(backend, a: Path, b: Path) -> float:
        config.SIM_BACKEND = backend
        config.SIM_MODEL_PATH = PATHS[backend]
        return embedding_similarity_sync(a, b)

    for b in backends:
        vals = []
        for i in anchors[:12]:
            for _, vp in variant_paths(pool[i]).items():
                vals.append(emb_pair(b, pool[i], vp))
        var_scores[b] = vals

    # self
    self_scores = {}
    for b in backends:
        self_scores[b] = [emb_pair(b, pool[i], pool[i]) for i in anchors[:12]]

    # SSIM categories
    for i in anchors[:12]:
        for _, vp in variant_paths(pool[i]).items():
            ssim_var.append(ssim_similarity_sync(pool[i], vp))
    for b in backends:
        for i, j in nn_pairs[b][:60]:
            ssim_nn.append(ssim_similarity_sync(pool[i], pool[j]))
    rand = [(rng.randrange(len(pool)), rng.randrange(len(pool))) for _ in range(60)]
    rand = [(i, j) for i, j in rand if i != j]
    for i, j in rand:
        ssim_rand.append(ssim_similarity_sync(pool[i], pool[j]))

    # random-pair scores per backend
    rand_scores = {b: [emb_pair(b, pool[i], pool[j]) for i, j in rand] for b in backends}

    def report(name, vals):
        v = np.array(vals)
        return f"{v.mean():.4f}±{v.std():.4f}"

    print(f"\n{'metric':<10}{'A self':>14}{'B benign':>18}{'C nn-distract':>18}{'D random':>18}{'B-C gap':>10}")
    for b in backends:
        c_vals = [emb_pair(b, pool[i], pool[j]) for i, j in nn_pairs[b]]
        gap = np.mean(var_scores[b]) - np.mean(c_vals)
        print(f"{b:<10}{report('', self_scores[b]):>14}{report('', var_scores[b]):>18}"
              f"{report('', c_vals):>18}{report('', rand_scores[b]):>18}{gap:>10.4f}")
    c_ssim = [ssim_similarity_sync(pool[i], pool[j]) for b in backends for i, j in nn_pairs[b][:30]]
    print(f"{'ssim':<10}{1.0:>14.4f}{report('', ssim_var):>18}{report('', c_ssim):>18}{report('', ssim_rand):>18}"
          f"{np.mean(ssim_var) - np.mean(c_ssim):>10.4f}")

    print("\nsuggested EMB_FLOOR (mean of random pairs):")
    for b in backends:
        print(f"  {b}: {np.mean(rand_scores[b]):.4f}")


if __name__ == "__main__":
    main()
