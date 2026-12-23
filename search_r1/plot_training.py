#!/usr/bin/env python3
"""Plot Search-R1 GRPO training dynamics from the verl console log.

Usage:
    /root/miniconda3/envs/verl/bin/python search_r1/plot_training.py \
        [log] [out_png]
"""

from __future__ import annotations

import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = sys.argv[1] if len(sys.argv) > 1 else "/sharedata/djx_oss/agentic_rl/search_r1/logs/grpo_full.log"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/sharedata/djx_oss/agentic_rl/search_r1/logs/training_curves.png"

text = open(LOG, encoding="utf-8", errors="ignore").read()

train_scores = [
    float(m) for m in re.findall(r"critic/score/mean:([0-9.]+)", text)
]
val_steps = [
    (int(s), float(v))
    for s, v in re.findall(
        r"step:(\d+) .*?val-core/searchr1/reward/mean@1:np\.float64\(([0-9.]+)\)", text
    )
]
if not val_steps:  # val block appears before the step line in some logs
    val_steps = [
        (20 * (i + 1), float(v))
        for i, v in enumerate(re.findall(r"val-core/searchr1/reward/mean@1:np\.float64\(([0-9.]+)\)", text))
    ]


def smooth(xs, w=9):
    out = []
    for i in range(len(xs)):
        lo, hi = max(0, i - w // 2), min(len(xs), i + w // 2 + 1)
        out.append(sum(xs[lo:hi]) / (hi - lo))
    return out


fig, ax = plt.subplots(figsize=(10, 5.5), dpi=130)
xs = list(range(1, len(train_scores) + 1))
ax.plot(xs, train_scores, color="#9ecae1", lw=0.8, alpha=0.55, label="train score/mean (per step)")
ax.plot(xs, smooth(train_scores), color="#2171b5", lw=2.0, label="train score/mean (moving avg, w=9)")

if val_steps:
    vs, vv = zip(*val_steps)
    ax.plot(vs, vv, color="#d94801", lw=2.2, marker="o", ms=6, label="val reward/mean@1 (greedy, 256 NQ)")

ax.set_xlabel("training step")
ax.set_ylabel("reward  (EM*0.7 + format*0.3)")
ax.set_title(f"Search-R1 GRPO training dynamics  (Qwen3.5-4B, NQ, {len(train_scores)} steps)")
ax.set_xlim(1, max(len(train_scores), 1))
ax.set_ylim(0, 0.6)
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT)
print(f"train points: {len(train_scores)}, val points: {len(val_steps)} -> {OUT}")
