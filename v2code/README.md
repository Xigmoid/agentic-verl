# V2Code · 多模态看图写代码 RL

基于 `verl` 自定义 `AgentLoop`（`@register("v2code_agent")`）的多模态图表代码复现（Visual-to-Code）GRPO 训练。

## 基本思路

- **“写代码 → 执行 → 看图 → 修改”闭环**：给定参考图表与复现指令，模型每轮输出完整 `matplotlib` Python 代码块（`response_mask = 1`）。`Visual2CodeAgentLoop` 为每条轨迹分配独立工作目录执行脚本，将 stdout/stderr 报错、当前相似度及可选回渲图以 user turn 回注上下文（`response_mask = 0`），驱动多轮迭代修复。
- **防作弊视觉相似度奖励**：
  ```text
  reward = FORMAT_SCORE × format_valid + CLIP_SCORE × sim
  sim    = (SIM_EMB_W × emb' + SIM_SSIM_W × ssim) × ink_guard
  ```
  默认 `FORMAT_SCORE = 0.2`、`CLIP_SCORE = 0.8`、`SIM_EMB_W = SIM_SSIM_W = 0.5`。`emb'` 为去白边后 DINOv2（或 CLIP）特征余弦按 `EMB_FLOOR = 0.69` 重标定至 `[0, 1]`；`ssim` 为纯 `cv2`/`numpy` 实现；`ink_guard = min(1, ink(render) / ink(ref))`（`ink` 为非白像素占比）将空白渲染的相似度直接压零，防止靠白底刷 SSIM。
- **可选验证阶段 LLM Judge**：支持接入外部 OpenAI 兼容多模态推理服务，在验证集上仅作观测记录（不修改训练奖励）。

## 数据流

<p align="center">
  <img src="assets/dataflow.svg" alt="V2Code 训练数据流" width="100%" />
</p>

## 依赖与数据准备

除支持多模态模型的 `verl` + `vLLM` 环境外，需安装：

```bash
pip install matplotlib pillow opencv-python numpy transformers
```

`v2code/scripts/preprocess_v2code.py` 支持两种数据构建模式：

1. **`v2code-images` 模式（真实图表，`run_grpo.sh` 默认读取 `*_pool.parquet`）**：
   ```bash
   python v2code/scripts/preprocess_v2code.py \
     --source v2code-images \
     --image-root /path/to/vis2code_images \
     --out-dir v2code/data \
     --val-ratio 0.2 \
     --max-pixels 1400000
   ```
   输出 `v2code_train_pool.parquet` 与 `v2code_val_pool.parquet`（自动过滤不可读或异常长宽比图像并缩放到像素预算内）。

2. **`spec` 模式（8 类合成图表模板）**：
   ```bash
   python v2code/scripts/preprocess_v2code.py --out-dir v2code/data --train-size 64 --val-size 8 --seed 0
   ```
   输出 `v2code_train.parquet` 与 `v2code_val.parquet`（使用时需通过 CLI 覆盖 `data.train_files` / `data.val_files`）。

Parquet 每行包含 `data_source="v2code"`、`agent_name="v2code_agent"`、`prompt`（含参考图绝对路径与文本指令）、`reward_model` 与 `extra_info`（`ref_image`、`task`、`index`、`task_id`、`chart_type`）。

## 配置说明

- **AgentLoop 注册**：`v2code/configs/agent_loop.yaml` 将 `v2code_agent` 映射至 `v2code_rl.agent_loop.Visual2CodeAgentLoop`。
- **训练超参**：`v2code/scripts/run_grpo.sh` 默认 `train_batch_size=32`、`rollout.n=8`、启用 `+algorithm.filter_groups.enable=True`（按 `score` 做动态采样过滤）、`prompt/response_length=16384`、`max_model_len=32768`、`enable_prefix_caching=False`、`lr=5e-7`、`kl_loss_coef=0.01`、`total_training_steps=150`。

运行时环境变量（`v2code_rl/config.py`）：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MODEL_PATH` | `Qwen/Qwen3.5-4B` | 多模态策略模型路径 |
| `V2CODE_MAX_TURNS` | `4`（脚本设为 `3`） | 最大交互轮数；`multi_turn.max_assistant_turns` 优先 |
| `V2CODE_PER_TURN_MAX_TOKENS` / `V2CODE_EXEC_TIMEOUT` | `2048` / `60` | 单轮生成 token 上限与代码执行超时（秒） |
| `V2CODE_WORKDIR_ROOT` | `./outputs/v2code_workspaces` | 每条轨迹隔离的工作目录根路径 |
| `V2CODE_FEEDBACK_IMAGE` / `V2CODE_SHOW_CLIP_IN_OBS` | `1` / `1` | 是否回传渲染图与当前相似度至 observation |
| `V2CODE_FORMAT_SCORE` / `V2CODE_CLIP_SCORE` | `0.2` / `0.8` | 格式分与视觉相似度分权重 |
| `V2CODE_SIM_EMB_W` / `V2CODE_SIM_SSIM_W` / `V2CODE_INK_GUARD` | `0.5` / `0.5` / `1.0` | 嵌入、SSIM 混合权重与 ink guard 开关 |
| `V2CODE_SIM_BACKEND` / `V2CODE_SIM_MODEL_PATH` / `V2CODE_EMB_FLOOR` | `dinov2` / `facebook/dinov2-base` / `0.69` | 相似度模型后端、路径与余弦下限（换 `clip` 需同步调整） |
| `V2CODE_SIM_DEVICE` | `cpu` | 相似度模型推理设备（默认不占训练卡） |
| `V2CODE_MAX_IMAGE_PIXELS` / `V2CODE_MAX_IMAGE_ASPECT` | `1400000` / `24` | 视觉 token 像素预算与最大长宽比裁剪上限 |
| `V2CODE_JUDGE_ENABLE` / `V2CODE_JUDGE_BASE_URL` / `V2CODE_JUDGE_MODEL` | `0` / `localhost:8777/v1` / `qwen3-vl-32b` | 可选验证阶段外部 LLM Judge 配置 |

## 启动训练、评测与测试

```bash
# 启动 GRPO 训练
export MODEL_PATH=/path/to/Qwen3.5-4B
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash v2code/scripts/run_grpo.sh

# 评测（需先启动 OpenAI 兼容推理服务，并传入 --base-url）
python v2code/scripts/eval_v2code.py --model /path/to/model --base-url "<VLLM_OPENAI_BASE_URL>"

# 运行离线单元测试
python v2code/tests/test_agent_loop.py
```
