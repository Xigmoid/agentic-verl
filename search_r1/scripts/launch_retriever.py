#!/usr/bin/env python3
"""Launch Search-R1's retrieval server with a single-GPU fp16 faiss index.

Why: Search-R1's retrieval_server.py clones the 61GB Flat index via
``faiss.index_cpu_to_all_gpus``; that path first stages the FULL fp32 index
(21M x 768 x 4B = 64.5GB) in temporary device memory before converting to
fp16 -> OOM on an 80GB card. Instead we build a ``GpuIndexFlat`` with
``useFloat16=True`` and stream the vectors over in chunks
(``reconstruct_n`` + ``add``), which never needs more than one chunk in
device memory. 21M docs: ~90s one-time load, 0.045s per query on A800.

Usage:
    python search_r1/launch_retriever.py [--upstream args passed through...]
"""

from __future__ import annotations
import os

import runpy
import threading

import faiss
import numpy as np

_CHUNK = 1_000_000  # 1M x 768 x 4B = 3GB per block

# FastAPI runs sync handlers in a thread pool -> concurrent GpuIndexFlat
# searches race on faiss's per-stream StackDeviceMemory (not thread-safe,
# crashes with 'p + size == head_' assert). Serialize all GPU searches;
# a single query takes ~45ms so this is not the bottleneck.
_search_lock = threading.Lock()


def _locked(cls):
    orig = cls.search

    def search(self, *args, **kwargs):
        with _search_lock:
            return orig(self, *args, **kwargs)

    cls.search = search


def _cpu_to_all_gpus_chunked(index, ngpus=-1, co=None, gpu_nodes=None):
    d = index.d
    res = faiss.StandardGpuResources()
    res.setTempMemory(2 * 1024**3)
    cfg = faiss.GpuIndexFlatConfig()
    cfg.useFloat16 = True  # 61GB fp32 -> ~30.5GB on device
    cfg.device = 0
    if index.metric_type == faiss.METRIC_INNER_PRODUCT:
        gindex = faiss.GpuIndexFlatIP(res, d, cfg)
    else:
        gindex = faiss.GpuIndexFlatL2(res, d, cfg)
    for start in range(0, index.ntotal, _CHUNK):
        n = min(_CHUNK, index.ntotal - start)
        block = np.ascontiguousarray(index.reconstruct_n(start, n))
        gindex.add(block)
    _locked(type(gindex))  # make GpuIndexFlat.search thread-safe
    return gindex


faiss.index_cpu_to_all_gpus = _cpu_to_all_gpus_chunked

if __name__ == "__main__":
    runpy.run_path(
        os.environ.get("SEARCHR1_SERVER_SCRIPT", "./Search-R1/search_r1/search/retrieval_server.py"),
        run_name="__main__",
    )
