"""Search-R1 agent-loop configuration via environment variables.

All tunables are read once at import time (same pattern as alfworld_rl.config).
"""

import os


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


# --- retrieval service -------------------------------------------------------
# FastAPI server from Search-R1: search_r1/search/retrieval_server.py
# (launch with Search-R1-main/retrieval_launch.sh; their tools.yaml uses :8808)
RETRIEVE_URL = os.getenv("SEARCHR1_RETRIEVE_URL", "http://127.0.0.1:8808/retrieve")
TOPK = _int("SEARCHR1_TOPK", 3)
REQUEST_TIMEOUT = _int("SEARCHR1_REQUEST_TIMEOUT", 60)
# Bound concurrent in-flight requests per AgentLoopWorker process: the wiki-18
# CPU faiss server takes ~11s per 16-query batch, an unbounded client pool will
# queue-delay every trajectory (their tools.yaml hit the same wall).
MAX_CONCURRENT = _int("SEARCHR1_MAX_CONCURRENT", 8)

# --- episode shaping ----------------------------------------------------------
MAX_TURNS = _int("SEARCHR1_MAX_TURNS", 4)          # fallback for multi_turn.max_assistant_turns
PER_TURN_MAX_TOKENS = _int("SEARCHR1_PER_TURN_MAX_TOKENS", 512)
# per-passage char cap (Search-R1 paper truncates passages to 500 chars)
DOC_MAX_CHARS = _int("SEARCHR1_DOC_MAX_CHARS", 500)
# whole <information> block char cap
OBS_MAX_CHARS = _int("SEARCHR1_OBS_MAX_CHARS", 3000)

# --- reward -------------------------------------------------------------------
ACC_SCORE = _float("SEARCHR1_ACC_SCORE", 0.7)        # EM on final <answer>
FORMAT_SCORE = _float("SEARCHR1_FORMAT_SCORE", 0.3)  # valid think/search/answer structure
