#!/bin/bash
# Wait for the no-think annotation batch to finish, then launch the thinking batch.
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl
export LITELLM_LOCAL_MODEL_COST_MAP=True
cd /sharedata/djx_oss/agentic_rl

while pgrep -f "scripts/annotate_miniswe.py" > /dev/null; do sleep 120; done

echo "$(date '+%F %T') batch1 done -> launching thinking batch" >> /tmp/opencode/watcher.log
for i in $(seq 0 7); do
  PORT=$((8000 + i))
  setsid nohup python scripts/annotate_miniswe.py \
    --api-base "http://127.0.0.1:$PORT/v1" \
    --shard "$i" --num-shards 8 --workers 5 --thinking \
    > "/tmp/opencode/annotate_think_g$i.log" 2>&1 < /dev/null &
done
echo "$(date '+%F %T') thinking batch launched" >> /tmp/opencode/watcher.log
