# Search-R1 · verl AgentLoop GRPO

基于 `verl` 自定义 `AgentLoop`（`@register("searchr1_agent")`）的多轮检索增强问答（RAG）强化学习训练。

## 基本思路

- **文本标签协议**：不依赖 function calling，模型每轮输出 `<think>...</think>` 搭配 `<search>query</search>` 或 `<answer>ans</answer>`。`qa_reward.parse_turn()` 解析输出（同类块出现多次时取最后一个；同时出现 `<answer>` 与 `<search>` 时 `<answer>` 优先）。检索返回的文档被截断排版为 `Doc 1(Title: ...) ...`，包装在 `<information>...</information>` 中以 user turn 回注上下文（`response_mask = 0`）。
- **复合奖励**：
  ```text
  reward = ACC_SCORE × EM(final_answer, targets)
         + FORMAT_SCORE × [整段协议格式有效 且 至少包含一次 <search>]
  ```
  默认 `ACC_SCORE = 0.7`、`FORMAT_SCORE = 0.3`。EM 采用小写、去标点、去英文冠词与空白压缩归一化；要求至少一次 `<search>` 以防止策略绕过检索直接猜答案。
- **Token 预算与终止**：最大交互轮数优先取 `multi_turn.max_assistant_turns`（缺省回退 `SEARCHR1_MAX_TURNS`）；单轮生成上限 `SEARCHR1_PER_TURN_MAX_TOKENS`（默认 512）；单篇文档截断 500 字符、整段 `<information>` 截断 3000 字符；最终按 `response_length` 硬截断。终止原因写入 `extra_fields["searchr1_finish_reason"]`（`answered` / `no_answer` / `context_overflow` / `response_budget`）。

## 数据流

<p align="center">
  <img src="assets/dataflow.svg" alt="Search-R1 训练数据流" width="100%" />
</p>

## 依赖与数据准备

除基础 `verl` + `vLLM` 环境外，需安装 `httpx` / `aiohttp`，并准备本地 FAISS + Wikipedia 索引（`e5_Flat.index`、`wiki-18.jsonl`）及上游 `Search-R1` 的 `retrieval_server.py`。

运行预处理脚本（默认读取 Hugging Face `RUC-NLPIR/FlashRAG_datasets` 的 `nq` 或 `hotpotqa` 子集，也支持 `--local-path` 读取含 `question` 与 `golden_answers` 字段的 JSONL）：

```bash
python search_r1/scripts/preprocess_nq.py \
  --dataset nq \
  --out-dir search_r1/data \
  --train-samples 8000 \
  --val-samples 256
```

输出 `searchr1_train.parquet` 与 `searchr1_val.parquet`，每行对应一个问题，包含 `prompt`（system + `Question: ...`）、`agent_name="searchr1_agent"`、`data_source="searchr1"`、`reward_model.ground_truth.target` 与 `extra_info`（`target`、`question`、`index`、`split`）。

## 配置说明

- **AgentLoop 注册**：`search_r1/configs/agent_loop.yaml` 将 `searchr1_agent` 映射至 `search_r1_rl.agent_loop.SearchR1AgentLoop`。
- **训练超参**：`search_r1/scripts/run_grpo.sh` 默认 `train_batch_size=16`、`rollout.n=8`、`max_prompt_length=4096`、`max_response_length=8192`、`lr=1e-6`、`kl_loss_coef=0.001`、`max_assistant_turns=4`。设置 `ALGO=dapo` 可启用 Clip-Higher（`0.2 / 0.28`）+ `token-mean` 聚合变体。

运行时环境变量（`search_r1_rl/config.py`）：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MODEL_PATH` | `Qwen/Qwen3.5-4B` | 策略模型路径 |
| `SEARCHR1_RETRIEVE_URL` | `localhost:8808/retrieve`（HTTP） | 检索服务 POST 地址 |
| `SEARCHR1_TOPK` | `3` | 每次检索返回文档数 |
| `SEARCHR1_MAX_CONCURRENT` | `8` | 并发检索请求上限 |
| `SEARCHR1_MAX_TURNS` | `4` | 单条轨迹最大检索轮数 |
| `SEARCHR1_PER_TURN_MAX_TOKENS` | `512` | 每轮生成最大 token 数 |
| `SEARCHR1_DOC_MAX_CHARS` / `SEARCHR1_OBS_MAX_CHARS` | `500` / `3000` | 单文档与单轮 `<information>` 字符截断上限 |
| `SEARCHR1_ACC_SCORE` / `SEARCHR1_FORMAT_SCORE` | `0.7` / `0.3` | 答案 EM 权重与格式分权重 |
| `ALGO` | `grpo` | 算法模式（`grpo` 或 `dapo`） |

## 启动运行与测试

1. 启动本地检索服务：

```bash
export SEARCHR1_SERVER_SCRIPT=/path/to/Search-R1/search_r1/search/retrieval_server.py
export INDEX_DIR=/path/to/wiki-18-e5-index
export RETRIEVER_MODEL=intfloat/e5-base-v2
export RETRIEVER_GPUS=0

bash search_r1/scripts/start_retriever.sh
```

2. 启动 GRPO 训练：

```bash
export MODEL_PATH=/path/to/Qwen3.5-4B
export CUDA_VISIBLE_DEVICES=1,2,3,4
bash search_r1/scripts/run_grpo.sh
```

3. 可选：教师模型拒绝采样与多轮 SFT：

```bash
TEACHER_MODEL=/path/to/teacher bash search_r1/scripts/run_rejection_sampling.sh 5000 8
MODEL_PATH=/path/to/student bash search_r1/scripts/run_sft_swift.sh
```

4. 运行离线单元测试：

```bash
python search_r1/tests/test_agent_loop.py
```
