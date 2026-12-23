#!/usr/bin/env bash
# Pull Docker images listed in a tasks parquet file with optional rolling cap.
# Usage: bash mswe_verl/scripts/download_images.sh --tasks mswe_verl/data/dev_tasks_sbv200.parquet --limit 20
set -euo pipefail

export DOCKER_HOST="${DOCKER_HOST:-unix:///var/run/docker.sock}"
MAX_IMAGES="${MAX_IMAGES:-60}"

TASKS=""; IDS=""; LIMIT=20
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks) TASKS="$2"; shift 2;;
    --ids-file) IDS="$2"; shift 2;;
    --limit) LIMIT="$2"; shift 2;;
    *) echo "unknown option: $1" >&2; exit 1;;
  esac
done

if [[ -z "$TASKS" ]]; then
  echo "Usage: $0 --tasks <tasks.parquet> [--ids-file <ids.txt>] [--limit N]" >&2
  exit 1
fi

TMP_LIST="$(mktemp)"
trap 'rm -f "$TMP_LIST"' EXIT

python3 - "$TASKS" "$IDS" "$LIMIT" <<'PY' > "$TMP_LIST"
import sys
import pandas as pd

tasks_path, ids_path, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
df = pd.read_parquet(tasks_path)
if ids_path:
    with open(ids_path, encoding="utf-8") as f:
        ids = {line.strip() for line in f if line.strip()}
    df = df[df.instance_id.isin(ids)]
for name in df["image_name"].head(limit):
    print(name)
PY

n=0
while read -r img; do
  [[ -z "$img" ]] && continue
  echo "[pull $((n+1))] $img"
  docker pull "$img" || echo "  [warn] pull failed: $img"
  n=$((n+1))
  count=$(docker images -q | wc -l)
  if (( count > MAX_IMAGES )); then
    docker image prune -f >/dev/null 2>&1 || true
  fi
done < "$TMP_LIST"

echo "done; images on disk: $(docker images -q | wc -l)"
