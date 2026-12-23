# Search-R1：多轮检索问答的 verl AgentLoop 与 GRPO 训练

本目录把 Search-R1 风格的“思考 → 检索 → 阅读 → 回答”流程接入 verl。它**不是**一个新的训练器：实际的训练入口仍是 `verl.trainer.main_ppo`，本目录通过注册名为 `searchr1_agent` 的自定义 `AgentLoop` 改变 rollout 的交互方式，再使用 verl 内置的 GRPO 和 PPO 更新流程。

这里使用的是经典的文本标签协议，而不是 OpenAI/Hermes 风格的 function calling。模型在每次生成中输出 `<search>…</search>` 或 `<answer>…</answer>`；检索结果由 AgentLoop 作为带 `<information>` 标签的用户消息追加回上下文。除 GRPO 外，目录中还包含一套独立的拒绝采样（rejection sampling）和 SFT 脚本，以及离线单测和日志绘图工具。

## 基本思路

一次 rollout 的大致过程如下：

```text
训练数据中的 system + question
                │
                ▼
     生成一个 assistant turn
                │
        ┌───────┴────────┐
        │                │
   <search>q</search>   <answer>a</answer>
        │                │
        ▼                ▼
 POST /retrieve       episode 结束
        │
        ▼
  <information>…</information>
  以 user turn 追加，mask=0
        │
        └──────► 下一次 assistant turn
```

1. `preprocess_nq.py` 把问题转换成 verl 可读的 parquet。每行包含渲染所需的 `prompt`、`agent_name`、`reward_model` 和 `extra_info`。
2. GRPO 对同一个问题采样 `rollout.n` 条 rollout。`SearchR1AgentLoop.run()` 从 `raw_prompt` 渲染初始 prompt，然后逐轮调用 verl 的 `server_manager.generate()`。
3. 模型输出由 `qa_reward.parse_turn()` 解析：同类动作块出现多次时取最后一个，同一轮同时出现 `<answer>` 和 `<search>` 时 `<answer>` 优先。若动作为检索，`search()` 异步调用检索服务，返回的文档被截断、排版为 `Doc 1(Title: …) …`，再包进 `<information>` 作为用户消息；若动作无法解析，则追加格式纠错提示并继续下一轮。
4. 一条 rollout 可以包含多个 assistant 轮次。只有 assistant token 的 `response_mask` 为 1；检索结果和纠错提示的 mask 为 0，不直接参与策略梯度。因此，模型学习的是如何写查询和答案，而不是学习复述检索到的文档。
5. 整条响应结束后，`qa_reward.compute_reward()` 根据最终答案的精确匹配（EM）和整段协议的格式有效性计算奖励；该标量作为 verl 的 `reward_score` 返回，随后由 verl 按 GRPO 组内相对优势进行更新。

### 奖励

默认的复合奖励是：

```text
reward = ACC_SCORE × EM(final_answer, targets)
       + FORMAT_SCORE × [整段格式有效 且 至少出现一次 <search>]
```

默认 `ACC_SCORE=0.7`、`FORMAT_SCORE=0.3`。因此，答案正确但格式不合法仍可得 0.7，格式合法但答案错误得 0.3，两者都满足得 1.0，均不满足得 0。这里的格式分要求响应中**至少出现一次 `<search>` 标签**，用于防止策略不做检索、只凭参数知识直接猜答案。该门槛在实现中按标签计数，而不是按真实检索调用次数计数。

EM 使用与 Search-R1 QA 评测一致的轻量归一化：转小写、去标点、去英文冠词并压缩空白。最终答案取响应中**最后一个**完整的 `<answer>…</answer>`。格式检查会先去掉 `<information>…</information>` 再运行状态机，并要求只有一个 `<answer>`、答案后没有非空白文本，且 `<search>`/`</search>` 与 `<answer>` 的标签成对正确。由于 Qwen3.x 模板会在生成提示中处理首个 think 标签，`compute_reward()` 会为响应补一个起始 think 标签；`is_valid_episode()` 也刻意不检查 think 标签数量平衡，而由状态转换约束真实结构。

### Token 预算与终止条件

- `rollout_config.multi_turn.max_assistant_turns` 优先决定最多 assistant 轮数；缺省时回退到 `SEARCHR1_MAX_TURNS`，脚本默认 4。
- 每轮生成最多 `SEARCHR1_PER_TURN_MAX_TOKENS`（默认 512）个 token，并受 `rollout.response_length` 约束。
- 生成前检查 `prompt_ids` 是否还能容纳本轮输出；追加检索结果后检查 response 预算。最终响应和 mask 会在 `response_length` 处硬截断。
- 终止原因写入 `extra_fields["searchr1_finish_reason"]`，可见值为 `answered`、`no_answer`、`context_overflow` 和 `response_budget`。达到轮数上限但未给出答案时保持 `no_answer`。
- 每条检索文档的正文截断到默认 500 字符，整个 `<information>` 块再截断到 3000 字符；无结果或检索失败时使用 `(no results found)` 占位。

## 目录结构

```text
search_r1/
├── configs/
│   └── agent_loop.yaml          # verl 的 AgentLoop 注册配置
├── search_r1_rl/
│   ├── __init__.py
│   ├── agent_loop.py            # @register("searchr1_agent") 与多轮循环
│   ├── config.py                # 通过环境变量读取检索/奖励配置
│   ├── qa_reward.py             # 动作解析、EM、格式状态机和奖励
│   └── retriever.py             # 异步 HTTP 客户端、重试、文档渲染
├── preprocess_nq.py             # 构建 NQ/HotpotQA 或本地 QA 的 parquet
├── launch_retriever.py          # 为上游 Search-R1 检索服务打补丁的启动器
├── start_retriever.sh           # 启动检索服务的 shell 脚本
├── run_grpo.sh                  # GRPO 训练入口
├── rejection_sampling.py        # 用 27B 模型做拒绝采样的生成循环
├── run_rejection_sampling.sh    # 多 GPU 分片启动并合并
├── merge_sft_shards.py          # 合并、按问题去重、选最短通过轨迹
├── run_sft_swift.sh             # 使用 ms-swift 的 SFT 参考配方
├── test_agent_loop.py           # 无 pytest 的离线检查脚本
└── plot_training.py             # 从 verl 控制台日志绘制训练曲线
```

`search_r1_rl` 是需要通过 `PYTHONPATH` 或安装到环境中的本地包；`configs/agent_loop.yaml` 将它注册成 verl 可加载的 agent loop。verl、Search-R1 检索服务和训练/推理引擎都不在本目录内。

## 环境与安装

### 版本边界

仓库中没有 `requirements.txt`、`pyproject.toml`、环境锁文件，也没有声明测试过的 verl 版本或 commit。源码直接依赖的 verl 接口包括：

```python
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
)
```

同时，`run_grpo.sh` 使用 `actor_rollout_ref.rollout.agent.default_agent_loop`、`agent_loop_config_path`、`data.return_raw_chat`、异步 vLLM rollout 等配置。请使用包含这些接口的 verl 版本，并按该版本的要求匹配 PyTorch、vLLM 和 Ray；本仓库无法据此给出可靠的最低 verl 版本号。检索服务本身也没有 vendoring，需要单独获取上游 Search-R1 源码。

### 依赖

- **GRPO**：verl（上述 AgentLoop API）、PyTorch、vLLM、Ray、transformers、`httpx`、`datasets`（仅预处理）、`pandas`/`pyarrow`（parquet）。
- **检索服务**：上游 Search-R1 的 `retrieval_server.py`、FastAPI 服务依赖、支持 GPU 的 FAISS、NumPy、E5 检索模型及其依赖。
- **拒绝采样**：`vllm`、`transformers`、`pandas`、`httpx`，以及训练好的/可用的教师模型。
- **SFT**：ms-swift、DeepSpeed，以及脚本启用的 Liger Kernel。
- **日志绘图**：`matplotlib`。

脚本默认使用两个 conda 环境名：GRPO、检索和拒绝采样使用 `sft35rl`，SFT 使用 `swift`。它们只是脚本约定，不是依赖声明。以下安装命令是依据源码 import 整理的示例，不是仓库自带的安装器：

```bash
# 自行准备一个可用的 Python 3 环境并激活
python -m pip install -e /path/to/verl
python -m pip install httpx datasets pandas pyarrow matplotlib
# PyTorch / vLLM / Ray 请按所选 verl 版本安装；FAISS 需 GPU 版本

# 另一个用于 SFT 的环境
python -m pip install ms-swift deepspeed liger-kernel
```

上游 Search-R1 的检索服务依赖按其项目要求安装。如果只使用一个兼容 `POST /retrieve` 的服务，可以不使用这里的 `start_retriever.sh`。

### 先替换硬编码路径

现有 shell 脚本开头的 `ROOT`、数据/模型/索引路径、Python 环境激活行，以及 `launch_retriever.py` 中传给 `runpy.run_path()` 的上游文件路径，都是特定集群的绝对路径。运行前至少应调整为：

- `ROOT=/path/to/agentic-rl`，即**包含 `search_r1/` 子目录的父目录**；
- `DATA_DIR=/path/to/agentic-rl/search_r1/data` 与 `CKPT_DIR=/path/to/checkpoints/...`；
- 模型目录、FAISS 索引、wiki-18 语料、E5 模型目录；
- `Search-R1` 源码目录（`launch_retriever.py` 的 `runpy.run_path()`）；
- 本机的 `source …/conda.sh` 和 `conda activate` 行，或将其删除并在调用前自行激活环境。

下文命令用 `/path/to/...` 表示这些位置，并假设路径常量已经修改、相应环境已经建好。脚本设置 `PYTHONPATH`、Ray 临时目录等的方式可以保留，但其中的目录也应改成可写路径。

## 数据准备

在 `search_r1/` 目录中运行预处理脚本。默认从 Hugging Face 的 `RUC-NLPIR/FlashRAG_datasets` 读取指定子集；`nq` 使用常规的 `train` / `test` split，`hotpotqa` 同理，并可选 `HF_ENDPOINT`：

```bash
cd /path/to/agentic-rl/search_r1
python preprocess_nq.py \
  --dataset nq \
  --out-dir /path/to/agentic-rl/search_r1/data \
  --train-samples 8000 \
  --val-samples 256
```

也可以读本地 JSONL；每行必须至少有 `question` 和非空的 `golden_answers`（也接受 `target` 或 `answer`）：

```bash
python preprocess_nq.py \
  --local-path /path/to/qa.jsonl \
  --out-dir /path/to/agentic-rl/search_r1/data \
  --train-samples 8000 \
  --val-samples 256
```

输出是：

- `searchr1_train.parquet`
- `searchr1_val.parquet`

一行对应一个问题。`prompt` 已包含系统提示和 `Question: …` 用户消息；`agent_name` 为 `searchr1_agent`，`data_source` 为 `searchr1`，`reward_model.ground_truth.target` 和 `extra_info.target` 保存答案列表，`extra_info` 还包含 `question`、`index` 和 `split`。`run_grpo.sh` 默认从 `$ROOT/search_r1/data/searchr1_{train,val}.parquet` 读取这两个文件。

**注意本地文件模式的数据泄漏风险**：当前实现对 train 和 val 都调用同一个 `_rows_from_local()` 并传入同一个 `--local-path`，所以验证集实际取自同一文件的前段，与训练集重叠。它不支持分别指定 train/val 文件。要得到独立验证集，不能直接依赖这个本地模式；上游 FlashRAG 的 `train` / `test` 分支没有这个问题。

## 检索服务

检索服务需要预先准备好的 wiki-18 E5 Flat FAISS 索引、对应语料和 E5 模型。本目录**没有**下载语料或构建索引的脚本。`start_retriever.sh` 期望 `IDX_DIR` 下有：

```text
/path/to/wiki-18-e5-index/
├── e5_Flat.index
└── wiki-18.jsonl
```

还需准备 `--retriever_model` 指向的 E5 模型目录。修改 `start_retriever.sh` 的 `ROOT`、`IDX_DIR`、模型路径，以及 `launch_retriever.py` 中的上游检索服务文件路径后，启动：

```bash
cd /path/to/agentic-rl
RETRIEVER_GPUS=0 bash search_r1/start_retriever.sh
```

`RETRIEVER_GPUS` 是可见 GPU 编号（默认 `4`）；启动器只使用可见设备中的第 0 张卡。`launch_retriever.py` 把上游的 `faiss.index_cpu_to_all_gpus` 替换为按 1M 向量分块的 `GpuIndexFlat` fp16 构建方式，并对 `search` 加锁，避免 FastAPI 线程池并发调用同一 FAISS GPU 索引时的线程安全问题。它通过 `runpy` 执行上游 `retrieval_server.py`，所以上游路径必须在本机存在。

客户端默认调用 `http://127.0.0.1:8808/retrieve`，但 `start_retriever.sh` 没有显式传端口；需确保上游检索服务确实监听这个地址，或者同步修改 `SEARCHR1_RETRIEVE_URL` 和上游启动参数。准备就绪后可按脚本注释中的请求做健康检查：

```bash
curl -s http://127.0.0.1:8808/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["who wrote Hamlet"],"topk":3,"return_scores":true}'
```

客户端与服务之间的 HTTP 契约是：

```json
POST {"queries": ["..."], "topk": 3, "return_scores": true}
→ {"result": [[{"document": {"contents": "title\ntext"}, "score": 0.7}]]}
```

`retriever.py` 对单次请求会尝试两次，中间等待 1 秒；最终失败只记录 warning 并返回空列表，不中止整个 rollout batch。失败结果与“检索为空”在模型侧看起来相同。每个 AgentLoop worker 进程内有自己的 `asyncio.Semaphore`，用于限制在途检索请求；这不是跨进程的全局限流。

## GRPO 训练

修改路径后，从包含 `search_r1/` 的目录启动。下面用 `GRPO_GPUS=1,2,3` 表示示例卡号，请替换为空闲 GPU；检索服务应使用另一张卡：

```bash
cd /path/to/agentic-rl
GRPO_GPUS=1,2,3 bash search_r1/run_grpo.sh
```

脚本会通过 conda 激活环境，然后运行 `python -m verl.trainer.main_ppo`。`GRPO_GPUS` 是逗号分隔的卡号，用来在未显式设置 `CUDA_VISIBLE_DEVICES` 时构造可见设备列表；如果调用前已经设置了 `CUDA_VISIBLE_DEVICES`，脚本会保留它。`trainer.n_gpus_per_node` 由可见设备数量计算，默认 `trainer.nnodes=1`。

主要默认配置（可在脚本末尾追加 Hydra override 覆盖）：

| 项目 | 默认值 |
|---|---|
| 算法 | `algorithm.adv_estimator=grpo` |
| 模型 | 本地 Qwen3.5-4B 目录 |
| prompt / response 长度 | 4096 / 8192 |
| rollout | vLLM，`mode=async`，TP=1，`rollout.n=8` |
| train batch / PPO mini batch | 15 / 15 |
| 每 turn 最大 token / 最大 assistant 轮数 | 512 / 4 |
| 学习率 | 1e-6 |
| KL 项 | `use_kl_loss=True`，系数 0.001，`low_var_kl` |
| clip ratio | 0.2 |
| 轮数、保存与验证频率 | 1 epoch；每 20 step 保存/验证；训练前不验证 |
| 日志 | 仅 `[console]` |

默认的 `15` 条 prompt × GRPO 的 `8` 条 rollout 会形成 120 条轨迹；脚本注释假设 3 张训练卡，并要求这个组合能被卡数整除。改动 batch、`rollout.n` 或 GPU 数时应一并检查这一点。

两个脚本内建的开关：

```bash
# 缩小 batch、n、步数，且不保存 checkpoint、不验证
SMOKE=1 GRPO_GPUS=1,2,3 bash search_r1/run_grpo.sh

# DAPO-lite 变体：Clip-Higher (0.2/0.28)、token-mean、KL
ALGO=dapo GRPO_GPUS=1,2,3 bash search_r1/run_grpo.sh
```

`ALGO=dapo` 并不是完整的 DAPO：脚本注释明确说明它只启用了 verl 原生支持的 Clip-Higher、token-mean 等项，Dynamic Sampling 并未被 trainer 实现或启用。该变体会把实验名和 checkpoint 目录切换到 `searchr1-qwen35-4b-dapo-kl`。

训练输出写入脚本的 `CKPT_DIR`（默认是 `/path/to/agentic-rl/checkpoints/rl/searchr1-qwen35-4b`，DAPO 变体则使用其 `-dapo-kl` 目录）。验证周期由 `trainer.test_freq` 控制，验证集来自 `data.val_files`。因为 `trainer.logger` 只有控制台，默认不会自动写日志文件；若要使用 `plot_training.py`，需要自行捕获并保存控制台输出。

## 拒绝采样与 SFT

这是一条**可选**的数据构造路径，不参与 GRPO 更新本身。`rejection_sampling.py` 使用一个独立加载的教师模型，逐轮执行相同的 think/search/answer 协议和检索；只保留最终答案 EM 正确且整条格式有效的分支，每道题保留一条最短的通过轨迹，最后合并成消息格式的 SFT 训练数据。

流程是：

1. 准备 `searchr1_train.parquet` 并保持检索服务可用。
2. 启动多个单卡 vLLM 教师进程，每个进程处理一个 shard；默认使用 3 个 shard。
3. 合并 shard 输出为 `sft_rejection_27b.jsonl`。
4. 用 `run_sft_swift.sh` 调用 ms-swift 对 SFT 基础模型做全参数训练。

```bash
cd /path/to/agentic-rl
# 第 1 个位置参数是任务数，第 2 个是每题的采样条数
REJECTION_GPUS="1 2 3" bash search_r1/run_rejection_sampling.sh 5000 8
GPUS=1,2,3 bash search_r1/run_sft_swift.sh
```

`REJECTION_GPUS` 使用空格分隔的 GPU 列表，`GPUS`（SFT 脚本）使用逗号分隔列表。拒绝采样脚本会为每个 shard 写 `search_r1/data/sft_rejection_27b_shard<i>.jsonl`，日志写 `search_r1/logs/rejection_shard<i>.log`；若任一 shard 失败，脚本会跳过合并。默认教师模型和 SFT 基础模型分别是脚本中配置的 Qwen3.8-27B 和 Qwen3.5-2B，路径都需要改成自己的本地目录。生成循环最多 4 轮、每轮 512 token、最大模型长度 8192，默认每题采样 8 次、温度 1.0、top-p 1.0。

只有已经输出答案、EM 为真、`compute_reward()` 达到至少 0.999 且 `info["format_valid"]` 为真的分支才会被保留。`rejection_sampling.py` 在构造整段检查文本时，把所有 assistant 轮次的开头补上 think 标签；SFT 记录里的 `messages` 则保留完整的 assistant/user 交替（包括检索观察）。`merge_sft_shards.py` 以 `question` 为键去重，用 `extra_info.asst_chars` 选最短轨迹。它的 `--n` 参数目前只接受解析、没有参与选择算法。

`run_sft_swift.sh` 是 ms-swift 的参考配方：全参数、bfloat16、SDPA、Liger Kernel，2 个 epoch，学习率 1e-5，`max_length=8192`，DeepSpeed ZeRO-2，最终输出目录在脚本的 `OUT`。它是另一套模型规模（2B）和另一套训练器配置，不保证与上面的 4B RL 模型或 checkpoint 直接互换。

## 测试、验证与绘图

轻量检查不依赖训练框架的完整启动流程，但**仍会 import verl 和 httpx**；它用假的 tokenizer、`server_manager` 和 HTTP 响应检查解析、奖励与 mask 行为：

```bash
cd /path/to/agentic-rl
python search_r1/test_agent_loop.py

# 额外请求真实检索服务，检查返回的文档能渲染成 "Doc 1(Title: ...)"
python search_r1/test_agent_loop.py --with-retrieval
```

这是普通 Python 脚本，输出 `N passed, M failed` 并用退出码表示是否失败，不是 pytest 套件。它验证的是奖励/解析和 AgentLoop 的 mock 行为，不覆盖真实 verl trainer、GPU 调度、检索索引启动或端到端训练。

仓库**没有独立的离线评测入口**。评测目前是 GRPO 训练过程中的验证：`trainer.test_freq=20` 时使用 `searchr1_val.parquet`，`rollout.val_kwargs.n=1`、贪心解码。验证同样走 `searchr1_agent` 和检索服务。`search_r1_rl/agent_loop.py` 把 `em`、`format_valid`、`n_search` 放进 `reward_extra_info`，按 verl 的指标管道上报；控制台具体指标名取决于 verl 版本，绘图脚本按 `val-core/searchr1/reward/mean@1` 解析 reward。

要从控制台日志绘图：

```bash
python search_r1/plot_training.py \
  /path/to/search_r1/logs/grpo.log \
  /path/to/search_r1/logs/training_curves.png
```

该脚本用正则从日志读取 `critic/score/mean` 和验证 reward；如果日志没有带 step 的验证块，会按每 20 step 生成验证横坐标。图标题、坐标轴上的模型/数据规模文字和固定纵轴范围 `0–0.6` 都是脚本常量，换实验后需要检查或修改。

## 已知限制与公开前清理项

- **路径与运行环境不可直接移植**：shell 脚本把集群绝对路径、conda 路径和环境名写死在源码中；`launch_retriever.py` 还通过绝对路径 `runpy` 上游文件。必须改路径或删除强制激活行后才会在别的机器上运行。
- **数据和索引准备不完整**：预处理可以下载 FlashRAG 数据集，但没有 wiki-18 语料/E5 index 的构建或下载脚本；这两项文件需要用户自行准备。检索服务也没有在本目录内被固定版本。
- **本地数据模式的验证集泄漏**：`--local-path` 会把同一文件的前若干行同时用于 train 和 val，不能当作独立 holdout；详见“数据准备”。
- **奖励是启发式规则**：目标是归一化后的精确匹配，不是 F1 或语义等价；格式检查依赖模型遵循标签协议，并不验证推理本身。格式奖励要求至少一次搜索，但答案正确、没有检索的响应仍可获得 `ACC_SCORE`。
- **搜索标签门槛不是实际调用计数**：格式检查只统计文本里的 `<search>` 标签。由于 `parse_turn()` 在同一轮同时看到 `<search>` 和 `<answer>` 时会优先返回 answer、跳过检索，理论上存在“响应中有搜索标签但未真正调用检索”的边界路径；奖励函数没有另外校验真实调用次数。
- **Qwen3.x think 标签的特判**：格式状态机会容忍缺失的 think 起始标签，并在检查前补一个；这使协议对 Qwen3.x 模板更宽容，也意味着不能把这个函数当作通用标签解析器。
- **检索失败静默降级**：HTTP 失败重试后返回空列表，与真正无结果合并处理；检索结果没有缓存，每个 worker 的并发限制也不是全局限制。
- **拒绝采样与 GRPO 的模板并不完全相同**：拒绝采样的 `render_ids()` 使用 `enable_thinking=True`，而 `run_grpo.sh` 明确设置 `apply_chat_template_kwargs.enable_thinking=False`。两者共享动作、检索结果渲染和奖励代码，但 token 模板和额外超参数是分别维护的，后续修改时要同步检查。拒绝采样还有一个默认 `n_tasks` 不能大于训练集行数的前提（超出时 `random.sample` 会报错），并且它会直接覆盖同名 shard 输出。
- **合并脚本的 `--n` 没有作用**；SFT 与 RL 的默认模型规模也不同，拒绝采样和 SFT 结果是独立的可选产物，不是 GRPO 的自动前置步骤。
- **评测和指标有限**：没有独立 eval 命令、公开基准结果文件或统计置信区间；`plot_training.py` 依赖日志文本格式，纵轴固定到 0.6，不能展示 1.0 的奖励上限。`run_rejection_sampling.sh` 的 shebang 写的是 Python，虽然内容是 Bash 脚本，应使用 `bash` 调用。
- **版本未锁定**：verl 的 AgentLoop API 属于框架接口；升级 verl 可能导致导入、配置键或 `AgentLoopOutput` 契约变化。当前目录无法证明任意 verl 版本都能运行。

### 敏感信息与硬编码位置

本次检查没有发现 API key、密码、访问令牌或认证头。默认服务地址是本机回环地址，不是私网服务；`hf-mirror.com` 是默认的 Hugging Face 镜像，并非凭证。公开前应处理下列位置：

| 文件 | 硬编码内容 |
|---|---|
| `run_grpo.sh` | 第 10–23、45–46、90 行：实验根目录、数据/checkpoint、缓存目录、conda 路径/环境名及模型目录 |
| `start_retriever.sh` | 第 10–15、22、30 行：实验根目录、索引目录、缓存、conda 路径/环境名及 E5 模型目录 |
| `launch_retriever.py` | 第 66 行：上游 `retrieval_server.py` 的绝对路径 |
| `rejection_sampling.py` | 第 30–37 行：实验根目录、数据目录、`sys.path` 插入路径及教师模型目录 |
| `merge_sft_shards.py` | 第 10–12 行：实验根目录、数据目录和最终 JSONL 路径 |
| `run_rejection_sampling.sh` | 第 10、15–20 行：实验根目录、缓存、conda 路径和环境名 |
| `run_sft_swift.sh` | 第 8–10、14–18、25 行：实验根目录、数据/输出目录、缓存、conda 路径与环境名、基础模型目录 |
| `plot_training.py` | 第 5、19–20 行：解释器示例及默认日志/图片的绝对路径 |
| `search_r1_rl/config.py`、`run_grpo.sh`、`start_retriever.sh` | 第 20 行、第 31 行、第 6–7 行：回环检索服务地址（可用环境变量覆盖）；`run_grpo.sh:17` 与 `start_retriever.sh:13` 默认使用外部镜像 |
