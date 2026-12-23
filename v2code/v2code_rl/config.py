"""visual2code runtime configuration (env-var driven so Ray workers inherit it)."""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# episode / rollout
# ---------------------------------------------------------------------------
# max coder rounds (each round = one LLM turn with a code block + one execution)
MAX_TURNS = int(os.environ.get("V2CODE_MAX_TURNS", "4"))

# per-turn generation budget: a full matplotlib program + brief reasoning
PER_TURN_MAX_TOKENS = int(os.environ.get("V2CODE_PER_TURN_MAX_TOKENS", "2048"))

# execution timeout per round (seconds)
EXEC_TIMEOUT = int(os.environ.get("V2CODE_EXEC_TIMEOUT", "60"))

# root directory for per-episode workspaces (code files + rendered images)
WORKDIR_ROOT = os.environ.get("V2CODE_WORKDIR_ROOT", "/sharedata/djx_oss/tmp/v2code_workspaces")

# python interpreter used to execute generated code (defaults to the training
# env's python, i.e. matplotlib/numpy are available)
PYTHON_BIN = os.environ.get("V2CODE_PYTHON_BIN", sys.executable)

# observation text is truncated to this many chars
MAX_OBS_CHARS = int(os.environ.get("V2CODE_MAX_OBS_CHARS", "3000"))

# feed the rendered image back into the conversation as a user-turn image so
# the policy can visually self-review ("react" with vision feedback).
#   "0" -> text-only observations (cheapest, mm alignment only covers the
#          reference image)
#   "1" -> attach the latest render to every execution observation
FEEDBACK_IMAGE = os.environ.get("V2CODE_FEEDBACK_IMAGE", "1") == "1"

# include the running CLIP similarity in the observation text
SHOW_CLIP_IN_OBS = os.environ.get("V2CODE_SHOW_CLIP_IN_OBS", "1") == "1"

# ---------------------------------------------------------------------------
# reward:  reward = FORMAT_SCORE * format + CLIP_SCORE * sim + EXEC_PENALTY * failures
# where sim = SIM_EMB_W * emb' + SIM_SSIM_W * ssim  (see clip_reward.py)
# ---------------------------------------------------------------------------
# fraction of LLM turns that produced a parseable ```python``` block (clean
# final-answer turns are excluded from the denominator)
FORMAT_SCORE = float(os.environ.get("V2CODE_FORMAT_SCORE", "0.2"))

# total weight of the visual similarity term (reproduction quality)
CLIP_SCORE = float(os.environ.get("V2CODE_CLIP_SCORE", "0.8"))

# similarity mixture: 0.5/0.5 after v2.  v1 (0.3 emb / 0.7 ssim) was fully
# hacked: the policy converged to near-blank renders that farm high SSIM off
# the white background while ignoring the reference content entirely
# (step-100 eval: DINOv2 emb' == 0 on all 10 val cases, reward 0.5-0.6).
# DINOv2 weight raised so semantics cannot be bypassed by background tricks
SIM_EMB_W = float(os.environ.get("V2CODE_SIM_EMB_W", "0.5"))
# back-compat alias for the old env name
SIM_CLIP_W = float(os.environ.get("V2CODE_SIM_CLIP_W", str(SIM_EMB_W)))
SIM_SSIM_W = float(os.environ.get("V2CODE_SIM_SSIM_W", "0.5"))

# ink guard against the blank-render SSIM hack: sim is scaled by
# min(1, ink(render)/ink(ref)) where ink = fraction of non-near-white
# pixels after autocrop.  A near-blank render has ink ~= 0 -> sim ~= 0
# regardless of SSIM; a faithful render (ink >= ref ink) is untouched.
INK_GUARD = float(os.environ.get("V2CODE_INK_GUARD", "1.0"))  # 0 disables

# ---------------------------------------------------------------------------
# val-time LLM judge (observability ONLY -- its verdict never touches the
# reward).  A Qwen VL model served via vLLM reviews each val render against
# its reference; blank / wrong-content renders are flagged and logged with
# image evidence under JUDGE_LOG_DIR.
# ---------------------------------------------------------------------------
JUDGE_ENABLE = os.environ.get("V2CODE_JUDGE_ENABLE", "1") == "1"
JUDGE_BASE_URL = os.environ.get("V2CODE_JUDGE_BASE_URL", "http://127.0.0.1:8777/v1")
JUDGE_MODEL = os.environ.get("V2CODE_JUDGE_MODEL", "qwen3-vl-32b")
JUDGE_API_KEY = os.environ.get("V2CODE_JUDGE_API_KEY", "EMPTY")
JUDGE_TIMEOUT = float(os.environ.get("V2CODE_JUDGE_TIMEOUT", "180"))
JUDGE_CONCURRENCY = int(os.environ.get("V2CODE_JUDGE_CONCURRENCY", "32"))
JUDGE_VAL_ONLY = os.environ.get("V2CODE_JUDGE_VAL_ONLY", "1") == "1"
JUDGE_LOG_DIR = os.environ.get(
    "V2CODE_JUDGE_LOG_DIR", "/sharedata/djx_oss/agentic_rl/v2code/outputs/rl_logs/val_judge"
)

# embedding backend: "dinov2" (default, structure-sensitive) or "clip"
SIM_BACKEND = os.environ.get("V2CODE_SIM_BACKEND", "dinov2")
SIM_MODEL_PATH = os.environ.get(
    "V2CODE_SIM_MODEL_PATH",
    "facebook/dinov2-base" if SIM_BACKEND == "dinov2" else "openai/clip-vit-base-patch32",
)

# raw cosine sims for unrelated images sit around the floor (calibrate on the
# actual pool via calibrate_reward.py); that level maps to 0
EMB_FLOOR = float(os.environ.get("V2CODE_EMB_FLOOR", "0.69"))
# back-compat alias for the old env name
CLIP_FLOOR = float(os.environ.get("V2CODE_CLIP_FLOOR", str(EMB_FLOOR)))

# device for the embedding backend ("cpu" keeps it off the training GPUs)
SIM_DEVICE = os.environ.get("V2CODE_SIM_DEVICE", "cpu")
# back-compat alias
CLIP_DEVICE = os.environ.get("V2CODE_CLIP_DEVICE", SIM_DEVICE)

# per failed (non-timeout) execution round, capped at 3 applications
EXEC_PENALTY = float(os.environ.get("V2CODE_EXEC_PENALTY", "0.0"))
