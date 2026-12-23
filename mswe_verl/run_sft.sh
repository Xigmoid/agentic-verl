#!/usr/bin/env bash
# SFT 启动(合并原 run_sft_qwen3_4b.sh / run_sft_qwen35_2b.sh / run_sft_qwen35_4b.sh)
# 数据: SWE-smith 833 条 no-think 教师轨迹(multiturn, assistant-only loss mask)
# 用法: bash mswe_verl/run_sft.sh [qwen3-4b|qwen35-2b|qwen35-4b] [extra overrides...]
#   SFT_GPUS=0,1,2,3 bash mswe_verl/run_sft.sh qwen35-4b
# 注意(qwen3.5 系): 必须 conda sft35(transformers>=5 才识别 qwen3_5 架构)且
#   use_fused_kernels=True, 否则 248k 词表全量 logits 反传 ~14GiB OOM
# 产物: $ROOT/checkpoints/sft/<key>-sft-smith(FSDP 权重, 见文件末尾合并命令)
set -euo pipefail

ROOT=/sharedata/djx_oss/agentic_rl
VERL_MAIN=/sharedata/djx_oss/verl-main
DATA=$ROOT/mswe_verl/data/sft/smith_nothink_train.parquet

MODEL_KEY=${1:-qwen35-4b}
[[ $# -gt 0 ]] && shift
case "$MODEL_KEY" in
    qwen3-4b)
        MODEL=/sharedata/mdl/Qwen/Qwen3-4B;   CONDA_ENV=verl;  PORT=29511
        EXPN=nothink-833-qwen3-4b;  FUSED_ARGS=""
        ;;
    qwen35-2b)
        MODEL=/sharedata/mdl/Qwen/Qwen3.5-2B; CONDA_ENV=sft35rl; PORT=29513
        EXPN=mswe-833-qwen35-2b; FUSED_ARGS="model.use_fused_kernels=True model.fused_kernel_options.impl_backend=torch"
        ;;
    qwen35-4b)
        MODEL=/sharedata/mdl/Qwen/Qwen3.5-4B; CONDA_ENV=sft35; PORT=29512
        EXPN=nothink-833-qwen35-4b; FUSED_ARGS="model.use_fused_kernels=True model.fused_kernel_options.impl_backend=torch"
        ;;
    *)
        echo "unknown model key: $MODEL_KEY (qwen3-4b | qwen35-2b | qwen35-4b)"; exit 1 ;;
esac

SFT_GPUS=${SFT_GPUS:-0,1,2,3}
N_GPUS=$(python3 -c "print(len('$SFT_GPUS'.split(',')))")
CKPT_DIR=$ROOT/checkpoints/sft/${MODEL_KEY}-sft-smith

cd "$VERL_MAIN"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"

# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES=$SFT_GPUS PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m torch.distributed.run --nnodes=1 --nproc-per-node=$N_GPUS --master-port=$PORT "$VERL_MAIN/verl/trainer/sft_trainer.py" \
    data.train_files=$DATA \
    data.train_batch_size=32 \
    data.max_token_len_per_gpu=32768 \
    data.max_length=32768 \
    data.micro_batch_size_per_gpu=1 \
    data.num_workers=4 \
    data.ignore_input_ids_mismatch=True \
    model.path=$MODEL \
    engine.attn_implementation=sdpa \
    $FUSED_ARGS \
    optim.lr=2e-5 \
    optim.lr_warmup_steps_ratio=0.03 \
    optim.lr_scheduler_type=cosine \
    trainer.total_epochs=2 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.project_name=smith-sft \
    trainer.experiment_name=$EXPN \
    trainer.default_local_dir=$CKPT_DIR \
    trainer.logger='[console]' \
    trainer.test_freq=-1 \
    "$@"

# FSDP -> HF 合并(必须在 $CONDA_ENV; qwen3_5 架构 verl 环境的 transformers 4.57 不识别):
#   conda activate sft35 && python -m verl.model_merger merge --backend fsdp \
#     --local_dir $CKPT_DIR/global_step_52 \
#     --target_dir $CKPT_DIR-hf
