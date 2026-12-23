#!/usr/bin/env bash
# Usage: INDEX_DIR=/path/to/wiki-18-e5-index bash search_r1/scripts/start_retriever.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUB_ROOT="$REPO_ROOT/search_r1"
INDEX_DIR="${INDEX_DIR:-$SUB_ROOT/data/wiki-18-e5-index}"
RETRIEVER_MODEL="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
export CUDA_VISIBLE_DEVICES="${RETRIEVER_GPUS:-0}"

exec python "$SUB_ROOT/scripts/launch_retriever.py" \
    --index_path "$INDEX_DIR/e5_Flat.index" \
    --corpus_path "$INDEX_DIR/wiki-18.jsonl" \
    --topk "${SEARCHR1_TOPK:-3}" \
    --retriever_name e5 \
    --retriever_model "$RETRIEVER_MODEL" \
    --faiss_gpu
