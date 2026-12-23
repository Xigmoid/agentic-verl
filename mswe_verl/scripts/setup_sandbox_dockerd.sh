#!/usr/bin/env bash
# 独立 dockerd 实例:数据落 /data/docker-sandbox(系统 dockerd 在 / 盘且不可动)。
# 用法: bash scripts/setup_sandbox_dockerd.sh   (幂等)
# 客户端: export DOCKER_HOST=unix:///data/docker-sandbox/docker.sock
set -euo pipefail

SB_ROOT=/data/docker-sandbox
SOCK=$SB_ROOT/docker.sock
PIDFILE=$SB_ROOT/docker.pid
LOGFILE=$SB_ROOT/dockerd.log

mkdir -p "$SB_ROOT/data" "$SB_ROOT/exec"

if [ -S "$SOCK" ] && DOCKER_HOST="unix://$SOCK" docker info >/dev/null 2>&1; then
    echo "sandbox dockerd already running at $SOCK"
    exit 0
fi

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "stale pidfile but process alive; waiting" >&2
    exit 1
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
    --registry-mirror=https://docker.1ms.run \
    --log-level=warn \
    >"$LOGFILE" 2>&1 &

for i in $(seq 1 60); do
    if DOCKER_HOST="unix://$SOCK" docker info >/dev/null 2>&1; then
        echo "sandbox dockerd ready: $SOCK (data-root=$SB_ROOT/data)"
        exit 0
    fi
    sleep 1
done
echo "sandbox dockerd failed to start; log:" >&2
tail -20 "$LOGFILE" >&2
exit 1
