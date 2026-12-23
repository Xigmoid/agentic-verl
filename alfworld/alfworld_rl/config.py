"""ALFWorld runtime configuration (env-var driven so Ray workers inherit it)."""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
# Root that contains train/ valid_seen/ valid_unseen/ (ALFWorld json_2.1.1 dump)
ALFWORLD_DATA_ROOT = os.environ.get(
    "ALFWORLD_DATA_ROOT", "/sharedata/djx_oss/data/alfworld-data/json_2.1.1"
)

TRAIN_SPLIT_DIR = os.path.join(ALFWORLD_DATA_ROOT, "train")
VAL_SPLIT_DIR = os.path.join(ALFWORLD_DATA_ROOT, "valid_unseen")

# ---------------------------------------------------------------------------
# rollout / episode
# ---------------------------------------------------------------------------
# max env steps per episode (ALFWorld's own default is 50 for RL)
MAX_STEPS = int(os.environ.get("ALFWORLD_MAX_STEPS", "30"))

# per-turn generation budget (an ALFWorld action is <20 tokens)
PER_TURN_MAX_TOKENS = int(os.environ.get("ALFWORLD_PER_TURN_MAX_TOKENS", "96"))

# how to expose the state's admissible commands:
#   "never"  -> never show them
#   "error"  -> show them only when the produced action was rejected (default)
#   "always" -> show them after every observation
SHOW_ADMISSIBLE = os.environ.get("ALFWORLD_SHOW_ADMISSIBLE", "error")

# ---------------------------------------------------------------------------
# env pool
# ---------------------------------------------------------------------------
# max number of live game envs kept per worker process (each one dlopen()s a
# 34MB fast-downward library, so this bounds RSS)
POOL_MAX_ENVS = int(os.environ.get("ALFWORLD_POOL_MAX_ENVS", "64"))

# worker threads used for blocking env calls.  IMPORTANT: keep this at 1.
# An env step is ~25ms of pure-Python (TatSu) work; more threads only add GIL
# convoy overhead and make everything *slower* (measured: 1t=9.5s, 2t=17s,
# 4t=19s, 8t=20s for the same workload).  Parallelism comes from the 8 Ray
# worker processes instead.
POOL_THREADS = int(os.environ.get("ALFWORLD_POOL_THREADS", "1"))

# max number of envs cached per game file (idle instances are reused across
# epochs so a game is only loaded once)
POOL_MAX_IDLE_PER_GAME = int(os.environ.get("ALFWORLD_POOL_MAX_IDLE_PER_GAME", "16"))

# ---------------------------------------------------------------------------
# reward shaping (keep small: a big penalty turns into "give up early")
# ---------------------------------------------------------------------------
# negative reward for an action that the env rejected (invalid command)
INVALID_ACTION_PENALTY = float(os.environ.get("ALFWORLD_INVALID_ACTION_PENALTY", "0.0"))
# negative reward when the episode hits the step limit without success
TIMEOUT_PENALTY = float(os.environ.get("ALFWORLD_TIMEOUT_PENALTY", "0.0"))
