#!/usr/bin/env bash
# Watchdog: let the current run reach step 100 (checkpoint + val@100), then
# restart from that checkpoint with DAPO-style dynamic sampling
# (algorithm.filter_groups) for the remaining steps 100 -> 150.
set -uo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
V2=$ROOT/v2code
LOG=$V2/outputs/rl_logs/grpo_full_b32_150steps.log
METRICS=$V2/outputs/rl_logs/metrics_b32_150steps.jsonl
CKPT=$ROOT/checkpoints/rl/v2code-qwen35-4b
WLOG=$V2/outputs/rl_logs/watchdog_step100.log
TRANSITION_LOG=$V2/outputs/rl_logs/grpo_b32_150steps_filtergroups.log

log() { echo "[$(date '+%F %T')] $*" | tee -a "$WLOG"; }

log "watchdog start; waiting for step-100 checkpoint AND val@100 metrics"

while true; do
    iter=$(cat "$CKPT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
    if [[ "${iter:-0}" -ge 100 ]] && grep -q '"val-core/v2code/reward/mean@1"' "$METRICS" \
       && [[ $(grep -c '"val-core/v2code/reward/mean@1"' "$METRICS") -ge 2 ]]; then
        log "step-100 checkpoint (iter=$iter) and 2nd val record present -> transitioning"
        break
    fi
    if ! pgrep -f "verl.trainer.main_pp[o]" >/dev/null; then
        log "ERROR: training process gone before step 100 (iter=$iter); aborting watchdog"
        exit 1
    fi
    sleep 120
done

log "stopping current run"
pkill -f "verl.trainer.main_pp[o]"
sleep 20
pkill -9 -f "verl.trainer.main_pp[o]" 2>/dev/null
sleep 10
pkill -9 -f "ray::" 2>/dev/null
sleep 15
for i in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -4 | paste -sd+ | bc)
    if [[ "${used:-0}" -lt 2000 ]]; then break; fi
    sleep 10
done
log "GPUs free: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -4 | tr '\n' ' ')"

log "relaunching with filter_groups (resume from step 100)"
cd "$V2" || exit 1
setsid nohup bash run_grpo.sh \
    data.train_batch_size=32 \
    trainer.total_epochs=2 \
    trainer.total_training_steps=150 \
    trainer.test_freq=50 \
    trainer.save_freq=50 \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    algorithm.filter_groups.enable=true \
    algorithm.filter_groups.metric=score \
    algorithm.filter_groups.max_num_gen_batches=4 \
    trainer.resume_mode=auto \
    > "$TRANSITION_LOG" 2>&1 < /dev/null & disown

sleep 60
if pgrep -f "verl.trainer.main_pp[o]" >/dev/null; then
    log "relaunch OK (pid $(pgrep -f 'verl.trainer.main_pp[o]' | head -1))"
else
    log "ERROR: relaunch failed, see $TRANSITION_LOG"
fi
