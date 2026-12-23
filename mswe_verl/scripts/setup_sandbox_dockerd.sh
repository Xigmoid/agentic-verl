#!/usr/bin/env bash
# Start an isolated dockerd instance for SWE-bench containers.
# Usage: SANDBOX_ROOT=./docker-sandbox bash mswe_verl/scripts/setup_sandbox_dockerd.sh
set -euo pipefail

SB_ROOT="${SANDBOX_ROOT:-$PWD/docker-sandbox}"
SOCK="$SB_ROOT/docker.sock"
PIDFILE="$SB_ROOT/docker.pid"
LOGFILE="$SB_ROOT/dockerd.log"

mkdir -p "$SB_ROOT/data" "$SB_ROOT/exec"

if [ -S "$SOCK" ] && DOCKER_HOST="unix://$SOCK" docker info >/dev/null 2>&1; then
    echo "sandbox dockerd already running at $SOCK"
    exit 0
fi

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "stale pidfile but process alive; waiting" >&2
    exit 1
fi

MIRROR_ARGS=()
if [[ -n "${DOCKER_REGISTRY_MIRROR:-}" ]]; then
    MIRROR_ARGS+=(--registry-mirror="$DOCKER_REGISTRY_MIRROR")
fi

nohup dockerd \
    --data-root="$SB_ROOT/data" \
    --exec-root="$SB_ROOT/exec" \
    --host="unix://$SOCK" \
    --pidfile="$PIDFILE" \
    --iptables=false \
    --ip6tables=false \
    --bridge=none \
    --storage-driver=overlay2 \
    "${MIRROR_ARGS[@]}" \
    --log-level=warn \
    >"$LOGFILE" 2>&1 &

for _ in $(seq 1 60); do
    if DOCKER_HOST="unix://$SOCK" docker info >/dev/null 2>&1; then
        echo "sandbox dockerd ready: unix://$SOCK"
        exit 0
    fi
    sleep 1
done

echo "sandbox dockerd failed to start; log:" >&2
tail -20 "$LOGFILE" >&2
exit 1
