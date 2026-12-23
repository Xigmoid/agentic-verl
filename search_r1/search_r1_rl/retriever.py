"""Async client for the Search-R1 retrieval server.

Server: ``search_r1/search/retrieval_server.py`` in the Search-R1 repo
(FastAPI, POST ``/retrieve``). Request/response contract::

    POST {"queries": ["..."], "topk": 3, "return_scores": true}
    ->  {"result": [ [ {"document": {"contents": "title\\ntext"},
                        "score": 0.7}, ... ], ... ]}

Passages are rendered exactly like Search-R1's ``_passages2string`` so a
model SFT-ed on their data sees the familiar ``Doc 1(Title: ...) text``.
"""

from __future__ import annotations

import asyncio
import logging
import re

import httpx

from . import config

logger = logging.getLogger(__name__)

# module-level shared client + semaphore: one per AgentLoopWorker process
_client: httpx.AsyncClient | None = None
_semaphore: asyncio.Semaphore | None = None

_WS_RE = re.compile(r"[ \t]+")


def _get_client() -> httpx.AsyncClient:
    global _client, _semaphore
    if _client is None:
        _client = httpx.AsyncClient(timeout=config.REQUEST_TIMEOUT)
        _semaphore = asyncio.Semaphore(config.MAX_CONCURRENT)
    return _client


async def search(query: str) -> list[dict]:
    """Return a list of ``{"contents": "title\\ntext", "score": float}``.

    Never raises: on failure logs a warning and returns [] so a flaky
    retrieval service degrades to "empty information" instead of killing
    the whole rollout batch.
    """
    payload = {"queries": [query], "topk": config.TOPK, "return_scores": True}
    for attempt in (1, 2):
        try:
            _get_client()  # lazy-init client + semaphore before first use
            async with _semaphore:
                resp = await _client.post(config.RETRIEVE_URL, json=payload)
                resp.raise_for_status()
            data = resp.json()
            results = data.get("result", [[]])[0]
            return [
                {
                    "contents": item.get("document", {}).get("contents", ""),
                    "score": item.get("score", 0.0),
                }
                for item in results
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("retrieval attempt %d failed for %r: %s", attempt, query[:80], exc)
            if attempt == 2:
                return []
            await asyncio.sleep(1.0)
    return []


def render_passages(docs: list[dict]) -> str:
    """Format retrieved docs; mirrors Search-R1 ``_passages2string``."""
    chunks: list[str] = []
    for idx, doc in enumerate(docs):
        content = _WS_RE.sub(" ", str(doc.get("contents", ""))).strip()
        title, _, text = content.partition("\n")
        text = text.strip()[: config.DOC_MAX_CHARS]
        chunks.append(f"Doc {idx + 1}(Title: {title}) {text}")
    return "\n".join(chunks)[: config.OBS_MAX_CHARS]
