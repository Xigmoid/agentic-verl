"""Plot the COMPLETE v2code GRPO training dynamics (steps 1-150).

Sources:
- steps 1-100: 33 sampled points reconstructed from session reports
  (reconstructed_step1_100.json) + full step timings from the progress bar
- steps 101-150: full metrics from the file-logger JSONL (deduped by step,
  last occurrence wins) + timings from the resumed run's progress bar
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

V2 = Path("/sharedata/djx_oss/agentic_rl/v2code/outputs/rl_logs")
S = json.load(open(V2 / "reconstructed_step1_100.json"))
T1 = json.load(open(V2 / "step_timings_1_100.json"))

# ---- full metrics 101-150 (dedupe: last record per step) ----
last = {}
for line in open(V2 / "metrics_b32_150steps.jsonl"):
    r = json.loads(line)
    if r.get("step"):
        last[r["step"]] = r["data"]

KEYMAP = {
    "reward": "critic/rewards/mean",
    "resp_len": "response_length/mean",
    "entropy": "actor/entropy",
    "kl": "actor/kl_loss",
    "grad": "actor/grad_norm",
}

def merged(key):
    """sampled 1-100 (short key) + full 101-150 (verl key)"""
    vkey = KEYMAP[key]
    pts = [(x, v) for x, v in zip(S["step"], S[key]) if v is not None]
    pts += [(s, m[vkey]) for s, m in sorted(last.items()) if vkey in m]
    return dict(sorted(pts))

# ---- timings 101-150 from the resumed run's progress bar ----
T2 = {}
for line in open(V2 / "grpo_b32_150steps_filtergroups.log"):
    m = re.search(r"\|\s+(\d+)/150 \[([^<]+)<", line)
    if m:
        step = int(m.group(1))
        parts = [int(x) for x in m.group(2).split(":")]
        if step >= 100 and len(parts) == 3:
            T2[step] = parts[0] * 3600 + parts[1] * 60 + parts[2]
t_all = {**{int(k): v for k, v in T1.items()}}
prev = t_all.get(100, None)
for s in sorted(T2):
    if prev is not None:
        t_all[s] = T2[s] - prev if s > 100 else T2[s]
    else:
        t_all[s] = T2[s]
    prev = T2[s]
# timings within the resumed run: elapsed restarts at step 100 -> durations
durs = {}
s_sorted = sorted(t_all)
for a, b in zip(s_sorted, s_sorted[1:]):
    d = t_all[b] - t_all[a]
    if 0 < d < 7200:
        durs[b] = d / 60  # minutes

fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
fig.suptitle("v2code GRPO (Qwen3.5-4B, batch 32) — steps 1-150", fontsize=13)

panels = [
    ("reward", "reward_mean", "#1f77b4"),
    ("resp_len", "response_len", "#2ca02c"),
    ("entropy", "entropy", "#9467bd"),
    ("kl", "kl_loss", "#d62728"),
    ("grad", "grad_norm", "#ff7f0e"),
]
for ax, (key, label, color) in zip(axes.flat, panels):
    pts = merged(key)
    xs, ys = zip(*sorted(pts.items()))
    full = xs[0] >= 101
    ax.plot(xs, ys, color=color, lw=1.4, marker="o" if not full else None, ms=3)
    ax.set_title(label + ("" if full else " (sampled ≤100)"))
    ax.grid(alpha=0.3)
    ax.axvspan(17, 66, color="red", alpha=0.07)
    ax.axvspan(145, 150, color="orange", alpha=0.15)
    ax.axvline(100, color="gray", ls=":", lw=1)

ax6 = axes[1, 2]
xs, ys = zip(*sorted(durs.items()))
ax6.plot(xs, ys, color="#17becf", lw=1.4)
ax6.set_title("step_time min (full 3-150)")
ax6.grid(alpha=0.3)
ax6.axvspan(17, 66, color="red", alpha=0.07)
ax6.axvspan(145, 150, color="orange", alpha=0.15)
ax6.axvline(100, color="gray", ls=":", lw=1)

axr = axes[0, 0]
for s, v, c in [(50, 0.2406, "gray"), (100, 0.5705, "green"), (150, 0.5599, "green")]:
    axr.plot([s], [v], "D", color=c, ms=7, zorder=5)
    axr.annotate(f"val@{s} {v:.3f}", (s, v), textcoords="offset points",
                 xytext=(6, 8), fontsize=8, color=c)
axr.annotate("collapse", (20, 0.06), fontsize=9, color="red")
axr.annotate("recovery", (75, 0.5), fontsize=9, color="green")
axr.annotate("plateau +\nentropy blowup", (128, 0.30), fontsize=8, color="darkorange")

fig.tight_layout()
out = V2 / "dynamics_full_150.png"
fig.savefig(out, dpi=130)
print("saved:", out)
