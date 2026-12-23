# v2code：看图写代码的可执行代码生成 RL

`v2code`（代码内部也称为 **visual2code**）是一个建立在 [verl](https://github.com/volcengine/verl) 上的强化学习子项目：模型只看到一张参考图表和一段文字要求，就要写出能真实运行的 Python 绘图代码；代码在环境中执行、渲染，渲染图再和参考图比较，作为奖励和下一轮反馈。训练使用 verl 自带的 **GRPO**，并通过一个自定义的 verl **AgentLoop** 把“写代码 → 执行 → 看图 → 改代码”的多轮过程接入 rollout。

这个目录不是独立 Python 包，也不是开箱即用的 benchmark：数据、模型权重、vLLM 服务和 verl 训练环境都需要自行准备。仓库没有提供依赖锁文件，且多个脚本保留了作者集群的内部路径；复用时请先按 [配置](#配置) 和 [使用前必须修改的地方](#使用前必须修改的地方) 调整。

## 目录

- [基本思路](#基本思路)
- [数据流](#数据流)
- [仓库结构](#仓库结构)
- [环境准备](#环境准备)
- [数据准备](#数据准备)
- [配置](#配置)
- [奖励与 LLM Judge](#奖励与-llm-judge)
- [训练：GRPO](#训练grpo)
- [在线测试与轨迹演示](#在线测试与轨迹演示)
- [评估与输出](#评估与输出)
- [辅助工具](#辅助工具)
- [实现细节与已知限制](#实现细节与已知限制)
- [使用前必须修改的地方](#使用前必须修改的地方)

## 基本思路

任务是 **visual2code / 看图写代码**：给参考图和“复现这张图”的指令，生成 matplotlib 程序。与普通的单轮代码生成不同，这里不要求模型一次写对，而是让代码在真实环境中执行，把执行结果以 observation 的形式回灌给同一个策略模型。

一个 episode 的交互结构如下：

```text
[system]   ReAct 风格的绘图程序提示词
[user]     任务指令 + 参考图
[assistant] 思考 + 完整 Python 代码块              ← 参与训练（mask=1）
[user]     执行结果 / 报错 / stdout               ← 不参与训练（mask=0）
           （可选：本轮渲染图 + 当前相似度）
[assistant] 根据反馈修改后的完整程序
...
[assistant] 不含代码块的最终回答，或到达轮数/长度上限后结束
```

几个关键设计：

- **环境即验证器。** 没有单独的 verifier 模型；验证来自真实的代码执行和渲染结果。执行输出、异常、stdout 以及可选的渲染图会作为下一轮 user 消息，让策略能够“看结果再修改”。
- **一个策略，多轮 rollout。** 每一轮都调用同一个策略的 `server_manager.generate`；模型轮次之间的代码执行和图像处理都在 AgentLoop 内完成。
- **奖励在 loop 内计算。** 奖励不是由外部 reward model 打的，而是由代码格式、渲染成功情况、渲染图与参考图的图像相似度，以及可选执行失败惩罚组合而成，直接放入 `AgentLoopOutput.reward_score`，供 verl 的 GRPO 分组计算优势。
- **图像相似度奖励。** 变量名和部分文档沿用“CLIP reward”（`CLIP_SCORE` 等）这一历史名称；**当前默认实现是 DINOv2 图像嵌入与 SSIM 的加权组合，并带非白像素比例（ink）防作弊项**。把 `V2CODE_SIM_BACKEND=clip` 才会使用 CLIP 图像嵌入。详见 [奖励与 LLM Judge](#奖励与-llm-judge)。
- **LLM judge 只是观测。** 验证阶段可选调用另一个视觉语言模型评审渲染图（白图、图表类型错误、内容严重缺失），但其结论**从不进入奖励**，只写日志和证据图片。

## 数据流

```text
preprocess_v2code.py
  ├─ spec 模式：随机生成 8 类 matplotlib 图表规范 → 渲染参考图
  └─ v2code-images 模式：真实可视化图片 → 清洗、缩放、8:2 划分
           │
           ▼
data/v2code_{train,val}_pool.parquet
  prompt=[{user: [image(file://...), text]}]
  extra_info={ref_image, task, ...}
  agent_name="v2code_agent"
           │
           ▼
verl PPO/GRPO trainer ── 按 agent_name 路由 ──► v2code_rl.agent_loop.Visual2CodeAgentLoop
                                                    │
                    ┌───────────────────────────────┴───────────────────────────────┐
                    │  generate → extract_code → CodeEnvironment.execute → render      │
                    │       ↑                                         │              │
                    │       └──── observation（含图像时附带渲染图）───┘              │
                    │  combined_similarity(ref, render) → reward_score                 │
                    └──────────────────────────────────────────────────────────────┘
           │
           ▼
AgentLoopOutput: prompt_ids / response_ids / response_mask / reward_score /
                 multi_modal_data(images) / extra_fields
           │
           ├─► GRPO：同 prompt 的 n 条回复成组，按 reward 组内相对比较
           └─► 验证：同一 loop + 可选 LLM judge 日志
```

AgentLoop 返回的 token 布局是：

- `prompt_ids`：最初的 system prompt 与数据中的 user 消息（含参考图的图像占位 token）。
- `response_ids`：之后所有 assistant 输出与环境 observation，其中 observation 也编码在 `response_ids` 里；因此拼接后是完整多轮对话。
- `response_mask`：assistant 生成的 token 为 1，环境 observation 的 token 为 0。
- `multi_modal_data["images"]`：按对话中出现的顺序返回所有图片，先是参考图，之后是回灌的渲染图。这样 verl 可以重新对齐图像占位 token 与像素数据。
- `extra_fields`：`v2code_rounds`、各轮相似度、`reward_breakdown`、结束原因、工作目录、judge 结果等诊断信息。

## 仓库结构

```text
v2code/
├── v2code_rl/
│   ├── agent_loop.py      # 核心：注册为 v2code_agent 的多轮 ReAct AgentLoop
│   ├── code_env.py        # 子进程执行生成代码、收集/校验渲染图
│   ├── clip_reward.py     # DINOv2/CLIP 图像嵌入 + SSIM + ink guard 相似度
│   ├── llm_judge.py       # 验证阶段的 OpenAI 兼容 VLM judge（仅观测）
│   ├── prompts.py         # 系统提示词、observation 模板、代码提取
│   ├── config.py          # 由环境变量驱动的运行时配置
│   └── __init__.py        # 导入时注册 v2code_agent
├── configs/agent_loop.yaml  # verl agent loop registry：name → Visual2CodeAgentLoop
├── preprocess_v2code.py   # 生成训练/验证 parquet 与参考图
├── verify_visual_tokens.py # 检查参考图是否超过视觉 token 预算
├── test_agent_loop.py     # 不依赖 vLLM 的离线 loop 测试（脚本化假模型）
├── test_agent_loop_online.py # 通过 OpenAI 兼容接口驱动真实 loop 的在线冒烟
├── demo_trajectory.py     # 生成单条轨迹的 Markdown/JSON 报告
├── eval_v2code.py         # 在验证集上批量评估并输出 JSON、图片
├── run_grpo.sh            # GRPO 训练启动脚本（含本次实验的超参）
├── deploy_vllm_100.sh     # 作者集群上的临时 vLLM 部署脚本（远程 Docker）
├── watchdog_step100.sh    # 作者集群上的 step-100 重启/续训看门狗脚本
├── calibrate_reward.py    # 在图片池上校准嵌入相似度 floor 的分析脚本
└── plot_dynamics.py       # 根据作者训练日志画训练动态图（输入文件未随仓库分发）
```

`data/`、`outputs/` 和模型目录是运行时产生的，不在此目录中。

## 环境准备

### 目标运行环境

- **verl**：必须是与 `verl.experimental.agent_loop.agent_loop` API 兼容的版本。代码直接导入 `AgentLoopBase`、`AgentLoopMetrics`、`AgentLoopOutput`、`register`、`DictConfigWrap`、`RLHFDataset`，并调用 `verl.trainer.main_ppo`。这个 API 位于 verl 的实验模块，仓库**没有记录 verl 的 commit 或版本要求**，更换 verl 后需要自行核对接口是否仍一致。
- **PyTorch 与多模态模型推理环境**：训练通过 verl 的 vLLM rollout 运行。`run_grpo.sh` 的默认配置是 4 卡、Qwen3.5-4B 多模态模型和 `vllm` 的 async rollout。
- **Python 依赖**：由 import 可见需要 `torch`、`transformers`、`numpy`、`pandas`（读写 parquet 还依赖 `pyarrow`）、`Pillow`、`opencv-python`（SSIM 实现用 `cv2`）、`httpx`、`aiohttp`、`omegaconf`、`matplotlib`。训练和推理还要安装 verl、vLLM 等，它们不由此目录管理。
- **需要额外下载的模型/权重**：
  - 策略模型：默认脚本使用 Qwen3.5-4B 多模态检查点（路径需自行替换）。
  - 相似度模型：默认 `facebook/dinov2-base`；选择 `clip` 后端时为 `openai/clip-vit-base-patch32`。**`clip_reward.py` 用 `local_files_only=True` 加载，必须先让模型进入本地 Hugging Face 缓存（或给出本地路径）。**
  - 可选的 judge 服务：默认配置指向一个 OpenAI 兼容的视觉模型服务（模型名示例 `qwen3-vl-32b`），不是训练必需。
- **已实证的版本线索**：`deploy_vllm_100.sh` 的注释记载临时服务使用镜像 `lazymio/vllm-backport:v0.13.0-sm80`（vLLM 0.13.0、transformers 5.17.0，用于支持 Qwen3.5 架构）；`clip_reward.py` 也处理了 `transformers>=5` 时 `get_image_features` 返回值的变化。这只是作者环境的线索，**本目录没有 requirements.txt / pyproject.toml 这样的依赖锁**。

### 安装

1. 准备一个装有 verl 及其依赖的 Python 环境。`run_grpo.sh` 会执行作者机器上某个 conda 安装路径下的 `conda.sh`，再 `conda activate sft35rl`；这两处都是作者机器的路径/environment 名称，必须改成自己的环境（或删除这段激活逻辑）。
2. 让 `v2code_rl` 和 verl 在 import 路径中。`run_grpo.sh` 的做法是把 `ROOT` 与 `ROOT/v2code` 置入 `PYTHONPATH`；对应到可移植布局：
   ```bash
   export PYTHONPATH=/path/to/agentic-rl:/path/to/agentic-rl/v2code:${PYTHONPATH:-}
   ```
   其中 `/path/to/agentic-rl` 是本子项目 `v2code/` 的父目录，也应是 verl 可被 `python -m verl.trainer.main_ppo` 找到的环境。
3. 安装缺失的通用依赖。仓库没有锁文件，以下是按源码 import 得到的包名，不是上游验证过的版本组合：
   ```bash
   python -m pip install torch transformers numpy pandas pyarrow pillow opencv-python httpx aiohttp omegaconf matplotlib
   ```
4. 把上面提到的模型放到本地，设置好权重路径/Hugging Face 缓存。运行脚本里的 cache、HF endpoint 等环境变量默认指向作者存储，需替换或自行 export。
5. `configs/agent_loop.yaml` 无需安装；只要 `PYTHONPATH` 正确，verl 会按 YAML 中的 `_target_` 导入并注册 `v2code_agent`。

## 数据准备

`preprocess_v2code.py` 支持两种数据来源；它们写出的 parquet 文件名不同，训练脚本默认读取的是 `*_pool.parquet`。

### 1）`spec` 模式：合成图表任务

```bash
cd /path/to/agentic-rl/v2code
python preprocess_v2code.py --train-size 64 --val-size 8 --seed 0
```

它会循环使用 8 类图表模板（折线、柱状、分组柱状、散点、饼图、直方图、双子图、面积图），按种子生成数据和绘图代码、渲染出参考图。参考图没有对应的 ground-truth 代码字段；**参考图本身就是任务规范**。输出：

```text
data/v2code_train.parquet
data/v2code_val.parquet
data/images/{train,val}_{id}.png
```

注意：`spec` 模式的输出文件名没有 `_pool` 后缀，而 `run_grpo.sh` 默认读 `v2code_train_pool.parquet` / `v2code_val_pool.parquet`；要使用合成数据，需要显式覆盖 `data.train_files` 与 `data.val_files`。

### 2）`v2code-images` 模式：使用真实可视化图片

```bash
python preprocess_v2code.py \
  --source v2code-images \
  --image-root /path/to/vis2code_images \
  --seed 0 \
  --val-ratio 0.2 \
  --max-pixels 1400000
```

它从 `--image-root` 读取 `.png`/`.jpg` 图片，丢弃不可读图片和长宽比超过阈值的异常细长图，按种子随机划分约 8:2 的 train/val，把保留图片缩放到像素预算以内后写入 `data/images/`。此模式输出：

```text
data/v2code_train_pool.parquet
data/v2code_val_pool.parquet
```

这是 `run_grpo.sh` 默认期望的文件名。该模式没有 ground-truth 代码，模型看到的就是图片；文件名中的 dataset 词会作为提示中的弱线索。原脚本的 `--image-root` 默认值是作者内部目录，**必须传自己的路径**。

### 行格式

每一行是一个 verl 风格的图文样本：

```python
{
    "data_source": "v2code",
    "prompt": [{"role": "user", "content": [
        {"type": "image", "image": "file:///abs/path/ref.png"},
        {"type": "text", "text": "请复现这张参考图：……"},
    ]}],
    "ability": "visual2code",
    "reward_model": {"style": "rule", "ground_truth": {"ref_image": "..."}},
    "extra_info": {"ref_image": "...", "task": "...", "index": 0,
                   "task_id": "...", "chart_type": "..."},
    "agent_name": "v2code_agent",
}
```

- `agent_name` 用于 verl 的逐样本 AgentLoop 路由；`reward_model.style="rule"` 只是占位，实际奖励在 loop 内算。
- `extra_info.ref_image` 和 `extra_info.task` 被 AgentLoop 直接读取，用作奖励参考图与 judge 的指令。
- `prompt` 中的图片是 `file://` 绝对路径。**移动数据目录后要重写 parquet 里的路径或重新生成数据**，否则图片无法读取。

### 检查视觉 token 预算

```bash
V2CODE_VLM=/path/to/Qwen3.5-4B python verify_visual_tokens.py --max-tokens 1536
```

脚本读取当前目录下的 `data/v2code_train_pool.parquet` 与 `data/v2code_val_pool.parquet`，用真实图像处理器计算每张参考图的视觉 token 数，超预算会以非零状态退出。它不适用于没有 `_pool` 后缀的 `spec` 模式输出（需要自行调整文件名）。

## 配置

### AgentLoop 注册

`configs/agent_loop.yaml` 只有两项，作用是把名字注册到 verl 的 agent loop registry：

```yaml
- name: v2code_agent
  _target_: v2code_rl.agent_loop.Visual2CodeAgentLoop
```

`run_grpo.sh` 通过 `actor_rollout_ref.rollout.agent.agent_loop_config_path=...` 引用它，并将 `actor_rollout_ref.rollout.agent.default_agent_loop` 设为 `v2code_agent`；数据行里的 `agent_name` 也设置为 `v2code_agent`。因此它既能路由单任务，也可以和其它带各自 `agent_name` 的 verl parquet 混在同一训练集中。

### 运行时环境变量

`v2code_rl/config.py` 在模块导入时读取环境变量；`run_grpo.sh` 先 export，再启动 Ray 训练，所以 worker 也会继承。**若直接改 `config.*`，不会自动同步到已经启动的 Ray worker；推荐通过环境变量配置。** 下表默认值取自 `config.py`（不是 `run_grpo.sh` 的覆盖值）。

| 变量 | 默认 | 含义 |
|---|---:|---|
| `V2CODE_MAX_TURNS` | 4 | 最大 assistant 轮数；`run_grpo.sh` 覆盖为 3，rollout 配置的 `multi_turn.max_assistant_turns` 优先 |
| `V2CODE_PER_TURN_MAX_TOKENS` | 2048 | 每轮生成上限 |
| `V2CODE_EXEC_TIMEOUT` | 60 | 每轮执行墙钟超时（秒） |
| `V2CODE_WORKDIR_ROOT` | 内部路径 | 每个 episode 的代码/渲染工作目录根 |
| `V2CODE_PYTHON_BIN` | `sys.executable` | 执行生成代码的 Python 解释器 |
| `V2CODE_MAX_OBS_CHARS` | 3000 | stdout/stderr observation 截断长度 |
| `V2CODE_FEEDBACK_IMAGE` | 1 | 是否把最新渲染图作为 observation 图片回灌 |
| `V2CODE_SHOW_CLIP_IN_OBS` | 1 | 是否在 observation 文本里加入当前相似度 |
| `V2CODE_FORMAT_SCORE` | 0.2 | 格式项权重 |
| `V2CODE_CLIP_SCORE` | 0.8 | 图像相似度项权重（历史名称，不代表必须用 CLIP） |
| `V2CODE_SIM_EMB_W` / `V2CODE_SIM_SSIM_W` | 0.5 / 0.5 | 嵌入相似度与 SSIM 的混合权重 |
| `V2CODE_INK_GUARD` | 1.0 | ink guard 乘数；为 0 时不启用 guard |
| `V2CODE_SIM_BACKEND` | `dinov2` | `dinov2` 或 `clip` 嵌入后端 |
| `V2CODE_SIM_MODEL_PATH` | 随后端取默认 | DINOv2/CLIP 本地模型名或目录；必须以 `local_files_only` 可加载 |
| `V2CODE_EMB_FLOOR` | 0.69 | 将余弦相似度重标定到 [0,1] 的无关图片 floor；换后端应重新校准 |
| `V2CODE_SIM_DEVICE` | `cpu` | 相似度模型设备；默认不占训练 GPU |
| `V2CODE_EXEC_PENALTY` | 0.0 | 每个失败轮次的惩罚（乘以 `min(failed_rounds,3)`）；默认关闭 |
| `V2CODE_MAX_IMAGE_PIXELS` | 1400000 | 输入模型前每张图的像素预算 |
| `V2CODE_MAX_IMAGE_ASPECT` | 24 | 回灌/输入图像的最大长宽比，超过则中心裁剪长边 |
| `V2CODE_JUDGE_ENABLE` | 1 | 是否启用验证阶段 LLM judge（仅观测） |
| `V2CODE_JUDGE_VAL_ONLY` | 1 | judge 是否仅在 `__validate__` 路径运行 |
| `V2CODE_JUDGE_BASE_URL` | `http://127.0.0.1:8777/v1` | judge 的 OpenAI 兼容 base URL |
| `V2CODE_JUDGE_MODEL` | `qwen3-vl-32b` | 服务端暴露的 judge 模型名 |
| `V2CODE_JUDGE_API_KEY` | `EMPTY` | judge 请求的 Bearer key 占位值，不是真实密钥 |
| `V2CODE_JUDGE_TIMEOUT` / `V2CODE_JUDGE_CONCURRENCY` | 180 / 32 | judge 超时与信号量并发 |
| `V2CODE_JUDGE_LOG_DIR` | 内部路径 | judge JSONL 与证据图片目录 |

奖励相关变量之间有耦合：如果设 `V2CODE_SIM_BACKEND=clip`，要同时设置对应的 `V2CODE_SIM_MODEL_PATH`，并用校准脚本重新确定 `V2CODE_EMB_FLOOR`；默认的 0.69 是作者为 DINOv2 标定的值。`run_grpo.sh` 还显式 export 了 `V2CODE_SIM_BACKEND=dinov2`、模型路径、CPU 设备、以及主要的 reward 权重。

### 训练超参

本目录没有单独的训练 YAML：`run_grpo.sh` 用调用 `python -m verl.trainer.main_ppo` 时的 Hydra CLI 覆盖作为主配置。脚本默认的主要设置是：

- 策略：Qwen3.5-4B 多模态模型；4 张 GPU，单机。
- 算法：`algorithm.adv_estimator=grpo`；`+algorithm.filter_groups.enable=True`，以 `score` 为指标做 DAPO 式动态采样过滤。
- rollout：batch 32、每条 prompt 采样 `n=8`、async vLLM、temperature 1.0、top_p 0.95、prompt/response 各 16384、max model len 32768、`max_assistant_turns=3`、**关闭 prefix caching**。
- actor：KL loss（`low_var_kl`，系数 0.01）、clip ratio 0.2、entropy 0.005、lr 5e-7、动态 batch、mini batch 16、每 GPU 最多 32768 token。
- 训练：`total_epochs=2`、`total_training_steps=150`、每 50 步保存/测试、`val_before_train=false`，logger 为 console+file。

这些是仓库记录的某次实验配置，不是通用最佳实践，也不应当被理解为性能承诺。所有值都可以在命令行用额外 Hydra override 覆盖。

## 奖励与 LLM Judge

### 图像相似度项

实现在 `clip_reward.py`。它**不是分类器给出的标签**，也不是可学习的 reward model，而是确定性的图像距离：

1. 参考图与渲染图分别做白边裁切（autocrop），用 DINOv2 或 CLIP 图像嵌入计算余弦相似度 `emb_raw`。
2. 余弦值经过 floor 重标定：

   ```text
   emb' = clip((emb_raw - floor) / (1 - floor), 0, 1)
   ```

   默认 `floor=0.69`。高于 floor 的部分才给分，0.69 的标定来自作者对无关图片的统计，可用 `calibrate_reward.py` 复核。
3. SSIM：两图 autocrop 后转灰度，缩放到 448×448，用 OpenCV 的高斯窗口实现全局 SSIM。
4. 混合：

   ```text
   sim = SIM_EMB_W * emb' + SIM_SSIM_W * ssim
   ```

   默认两项各 0.5。
5. **ink guard**：在未裁剪的整幅画布上计算非近白像素占比 `ink(render)`、`ink(ref)`，再乘

   ```text
   min(1, ink_render / max(ink_ref, 1e-4))
   ```

   默认 `V2CODE_INK_GUARD=1`。纯白/近白渲染会被压到接近 0，堵住“用白底和参考图拿高 SSIM”的作弊。为 0 时完全不带这一项。`sim` 在 `out` 中还会保存 `emb_raw`、`emb_rescaled`、`ssim`、`ink_*` 等细节。

### 总奖励

设 `code_turns` 为产生可解析代码块的轮数，`format_errors` 为尚未产生成功渲染时“无代码块”的轮数；产生过成功渲染之后的最终无代码回答是正常结束，不计入格式错误。`format_score = code_turns / (code_turns + format_errors)`。则默认奖励是：

```text
reward = 0.2 * format_score + 0.8 * sim_score               （至少有一次成功渲染时）
reward = 0                                                     （从未成功渲染时）
reward += V2CODE_EXEC_PENALTY * min(failed_rounds, 3)          （仅当惩罚系数非 0）
```

需要特别注意的是：

- **`sim_score` 是最后一次成功渲染的相似度，不是所有轮次的最佳值。** `v2code_best_sim` 只用于诊断记录，不参与奖励；如果最后一轮代码执行失败，会回落到最近一次成功的相似度。若没有任何成功渲染，即使格式全对，奖励也强制为 0，格式分同时记为 0。
- `EXEC_PENALTY` 默认是 0.0；启用时为**加法**的负值才有惩罚效果（例如设成负数）。代码实际把所有 `success=False` 的轮次计入 `failed_rounds`，包括编译错误、超时和无效渲染，并未像 `config.py` 注释所说区分 timeout。
- 这是由环境执行结果定义的稀疏/程序化奖励，没有学习式 reward model。相似度奖励与 SSIM/ink guard 的具体权重都可见于源码，可按自己的数据重设并校准。

### 验证阶段的 LLM Judge

`llm_judge.py` 把参考图和最终渲染图（缩为最长边 896 的 PNG data URI）发给一个 OpenAI 兼容的 `/chat/completions` 端点，要求它只返回 JSON，判断：

- `blank`：空白/近空白画布；
- `wrong_chart_type`：图表类型根本不对；
- `major_missing`：图表类型对，但明显缺数据系列、坐标轴、图例、标签或不可读；
- `quality`：`good` / `partial` / `severe`，以及简短原因。

**Judge 的判决永远不进入 `reward_score`。** 它用于在训练验证时尽早发现 reward hacking。每次评审把记录追加到 `<V2CODE_JUDGE_LOG_DIR>/step{step:04d}.jsonl`；被判 severe 的案例还会把参考图/渲染图复制到 `step{step:04d}/` 作为证据。请求失败会被捕获并记成 `quality="error"`，不会中断 rollout；但可能增加等待时间。`llm_judge.judge_render` 默认仅在 kwargs 中 `__validate__=True` 或 `V2CODE_JUDGE_VAL_ONLY=0` 时触发；**独立脚本 `eval_v2code.py` 没有传 `__validate__`，因此在默认的 VAL_ONLY=1 下不会运行 judge**。若训练中不需要 judge，可直接 `V2CODE_JUDGE_ENABLE=0`。

## 训练：GRPO

### 启动

从 `v2code` 目录运行：

```bash
bash run_grpo.sh
```

轻量快速验证配置：

```bash
SMOKE=1 bash run_grpo.sh
```

SMOKE 模式会向命令中插入一组 Hydra 覆盖（用户额外参数仍放在最后），因此会变成 train batch 4、每条 prompt `n=2`、mini batch 4、2 步、关闭保存/测试与训练前验证。它仍然使用 GPU（默认 4 卡）并需要真实数据、模型和 verl 环境，**不是 CPU 单元测试**。

也可以在脚本后直接追加任何 Hydra override，例如：

```bash
bash run_grpo.sh actor_rollout_ref.rollout.temperature=0.8
```

### 开始前必须改的地方

`run_grpo.sh` 的 `ROOT`、`DATA_DIR`、`CKPT_DIR`、模型路径、缓存目录、`conda` 激活路径都写死在作者集群上。运行前至少需要：

- 把 `ROOT` 改成本地仓库的 `agentic-rl` 父目录（`PYTHONPATH` 和 `agent_loop_config_path` 都依赖它）；
- 把 `actor_rollout_ref.model.path` 改成自己的 Qwen3.5-4B 多模态权重目录；
- 确认 `DATA_DIR` 下有 `v2code_train_pool.parquet` 和 `v2code_val_pool.parquet`，否则生成上一步 `spec` 的数据并覆盖 `data.train_files` / `data.val_files`；
- 替换所有 `*_CACHE*`、`TMPDIR`、`HF_HOME`、`V2CODE_WORKDIR_ROOT`、`V2CODE_JUDGE_LOG_DIR`、`VERL_FILE_LOGGER_PATH` 等内部路径，并改掉 hard-code 的 conda 激活逻辑；
- 如果使用奖励模型，确保 DINOv2/CLIP 权重已在本地缓存且 `V2CODE_SIM_MODEL_PATH` 可被 `local_files_only=True` 的加载器读取；
- 确认 `CUDA_VISIBLE_DEVICES` 与实际 GPU 分配一致。

`run_grpo.sh` 还显式关闭了 vLLM prefix caching（`actor_rollout_ref.rollout.enable_prefix_caching=False`）。这与 `deploy_vllm_100.sh` 中记载的多模态 prefix caching 状态污染问题一致，不建议随意打开。

### 训练输出

- 检查点、verl 的结果目录：由 `trainer.default_local_dir` 决定（脚本内是内部路径）。
- 逐步指标：`trainer.logger='[console,file]'` 且 `VERL_FILE_LOGGER_PATH` 指定 JSONL 路径；脚本注释说明 console 日志会随运行滚动丢失，用文件 logger 持久化。
- 每个 rollout 的工作目录由 `Visual2CodeAgentLoop` 在 `V2CODE_WORKDIR_ROOT/<时间>_<uuid>/` 中创建，包含 `code_round_N.py`、成功渲染时的 `render_round_N.png`（由 `output.png` 或其他新图片生成快照）以及模型按约定写出的 `output.png`。episode 的路径在 `extra_fields["work_dir"]`，可用于排查。
- verl 的验证指标（如 reward 聚合）由 trainer 记录；`config.JUDGE_LOG_DIR` 下有单独 judge 日志。

## 在线测试与轨迹演示

三条在线路径（`test_agent_loop_online.py`、`demo_trajectory.py`、`eval_v2code.py`）都复用 `OpenAICompatServerManager`：它不是 verl 的 `LLMServerManager`，而是把 loop 里的语义对话重新发到 `/v1/chat/completions`，并把返回文本用本地 tokenizer 编码回 token ids。这可以端到端验证 loop 逻辑，但**不保证与 verl token-in/token-out 的 vLLM rollout 在 token 级完全一致**；它不提供 logprobs。

### 1）启动一个 OpenAI 兼容 vLLM 服务

`deploy_vllm_100.sh` 是对作者内网主机的 SSH + Docker 包装（镜像、GPU、远程目录、端口都是作者环境）。如果自己有 GPU，可以用与它等价的 vLLM 参数启动（去掉 ssh/docker 部分）：

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve /path/to/Qwen3.5-4B \
  --served-model-name qwen35-4b \
  --port 8999 --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching
```

`--no-enable-prefix-caching` 是部署脚本强调需要的设置。需要多模态 Qwen3.5 支持时，应使用与该架构匹配的 vLLM 版本/镜像（作者记录的是 v0.13.0 backport 镜像）。如果你使用自己的服务，把下面所有 `--base-url` 换成实际地址即可。

### 2）离线 loop 测试（不需要 vLLM）

```bash
V2CODE_TEST_MODEL=/path/to/Qwen3.5-4B python test_agent_loop.py
```

它用 `ScriptedLLM` 模拟策略：第一轮返回包含 matplotlib 代码块的程序，第二轮返回最终回答。测试仍使用真实的 Qwen tokenizer/processor、真实代码执行和真实图像相似度模型，断言 token/mask 记账、图像顺序、渲染图收集、奖励分项和 `final_answer` 结束原因。需要已安装 verl、真实图像处理器和相似度模型。`--no-feedback-image` 可测试不回灌渲染图的路径。

### 3）在线冒烟测试

```bash
V2CODE_TEST_MODEL=/path/to/Qwen3.5-4B python test_agent_loop_online.py \
  --base-url http://127.0.0.1:8999/v1 \
  --model qwen35-4b \
  --parquet data/v2code_val_pool.parquet \
  --row 0
```

它从验证 parquet 取一条样本，调用真实模型完成“看图 → 写代码 → 执行 → 回灌渲染图 → 算奖励”的在线流程，并打印 breakdown、轮数、finish reason 与工作目录。`--temperature` 默认 0.0，`--max-turns` 默认 3。原始脚本的默认 `--base-url` 是作者内网地址，需显式传自己的。

### 4）生成一条可读轨迹

```bash
V2CODE_TEST_MODEL=/path/to/Qwen3.5-4B python demo_trajectory.py \
  --base-url http://127.0.0.1:8999/v1 --model qwen35-4b \
  --parquet data/v2code_val_pool.parquet --row 0 \
  --out-dir outputs/demo_trajectory
```

默认 `max-turns=4`、`temperature=0.6`。输出目录包含：

```text
reference.png / instruction.txt
trajectory.json          # 对话、逐轮代码/obs、相似度、最终结果
report.md                # 人可读的报告，含图片链接
code_round_N.py
render_round_N.png       # 成功渲染的每轮快照
```

注意 `demo_trajectory.py` 写出的 `report.md` 里有两处奖励公式是过时的 `0.3*emb + 0.7*ssim` 文案，而实际配置默认是 0.5/0.5；以 `trajectory.json` 的 `reward_breakdown` 和 `v2code_rl/config.py` 为准。这也是代码里可见的历史残留，不是本 README 的建议公式。

## 评估与输出

`eval_v2code.py` 用独立 OpenAI 兼容服务在验证样本上做贪心评估（temperature 0、top_p 1），通过真实的 `Visual2CodeAgentLoop` 执行，奖励定义与训练相同。它不依赖 verl 的 rollout server，而是加载 `--model` 指明的 tokenizer/processor 来构造 loop。

```bash
python eval_v2code.py \
  --parquet data/v2code_val_pool.parquet \
  --rows 0 1 2 3 4 5 6 7 8 9 \
  --model /path/to/merged-rl-checkpoint-or-model \
  --model-name qwen35-4b \
  --base-url http://127.0.0.1:8999/v1 \
  --max-turns 3 \
  --out outputs/rl_logs/eval_10cases.json
```

- `--model`：用于 tokenizer/processor 的本地模型目录（也可以是微调后合并的检查点）；`--model-name` 是 vLLM 服务端注册的模型名。二者不要混淆：服务端必须以 `qwen35-4b` 暴露。
- `--rows` 是 parquet 行号，默认 `0..9`；若验证集不足 10 行，要显式传有效行号。
- 默认 `--out` 在 `outputs/rl_logs/` 下；写文件前不会创建父目录，若自定义路径，请先 `mkdir -p`。
- 逐样本打印并写入 JSON：`reward`、`format`、`sim`、`emb`、`ssim`、`rounds`、`code_turns`、`failed_rounds`、`finish`、`work_dir` 等；摘要输出 mean/max reward、`sim(last success)` mean/max 和 zero-reward 数量。**这些是脚本计算出的指标，不是仓库预存的实验结论。**
- 无论 `--out` 在哪，它还会把每个 case 的参考图与最后一张渲染快照复制到 `outputs/val/caseNN_reference.png` 与 `caseNN_render.png`。

训练/验证的每个 episode 输出同样有 `extra_fields["work_dir"]`、`v2code_sims`（每次成功渲染的全部分数）、`v2code_best_sim`（仅诊断）、`v2code_last_sim`（实际决定 `sim_score`）、`v2code_finish_reason`（`final_answer` / `step_limit` / `context_overflow` / `response_budget`）以及 `reward_breakdown`。

## 辅助工具

### 相似度校准

```bash
python calibrate_reward.py --n-pool 200 --n-anchor 30
```

它在图片池上比较 CLIP、DINOv2、SSIM 对“良性变体 / 同类干扰图 / 随机图”的分布，并打印建议的随机对均值作为 `EMB_FLOOR` 参考。脚本的 `IMG_ROOT` 是作者内部路径，且 `variant_paths` 会把变体写到一个硬编码临时目录（该目录不存在时可能失败）；使用前需修改这两处。脚本会临时改 `config.SIM_BACKEND`/`SIM_MODEL_PATH`，只适合单独运行的分析进程，不要在训练进程中调用。

### 视觉 token 预算检查

见[数据准备](#数据准备)一节的 `verify_visual_tokens.py`。

### 训练动态图、看门狗

- `plot_dynamics.py` 读取 `reconstructed_step1_100.json`、`step_timings_1_100.json`、`metrics_b32_150steps.jsonl` 以及某次续训日志等作者离线产物；这些输入**没有随仓库分发**，路径也是内部路径。脚本里还硬编码了若干历史验证点数字和注释，仅是该次实验的可视化残留，不能当作可复现结果。
- `watchdog_step100.sh` 是作者集群上的运维脚本：等待 step 100 检查点与第二次验证指标就绪，然后 `pkill` 当前训练、释放 GPU 并带 `filter_groups`、`resume_mode=auto` 重启。它依赖固定的内部路径、进程名和 `nvidia-smi`，而且会杀进程，**不要在没有逐行检查和改路径的情况下运行**。常规训练不需要它。

## 实现细节与已知限制

- **AgentLoop 与 verl 的契约**：`AgentLoopOutput.prompt_ids` 是最初的 system/user 序列，后续轮次全部编码在 `response_ids` 中；observation token 的 mask 为 0，不参与策略梯度。`response_ids` 会硬截断到 `rollout.response_length`，避免 verl padding 后长度不齐导致 `torch.cat` 失败。
- **停止条件**：模型输出中提取不到代码块，且本轮之前已经有过成功渲染时，才以 `final_answer` 正常结束。还没成功渲染过时，无代码的轮次会记一次格式错误、给出纠错 observation 并继续。轮数达到上限为 `step_limit`；在生成本轮前如果 `prompt_ids + per_turn_max_tokens > prompt_length` 为 `context_overflow`；每轮 observation 之后若 `response_ids + per_turn_max_tokens > response_length` 为 `response_budget`。
- **代码提取**：`prompts.extract_code` 先去掉 `<think>...</think>` 或 `<mm:think>...</mm:think>` 思考块，再取最后一个非空的 `python` / `py` / 无语言标签代码块；如果生成被 token 上限截断在半开的 fence 里，会把 open fence 之后的尾巴当作代码交给环境，从而得到真实报错反馈。因此一个回答里若含多个代码块，以最后一个为准。
- **执行隔离的边界**：`CodeEnvironment` 为每个 episode 新建时间戳+uuid 的工作目录，用当前 Python 子进程（`V2CODE_PYTHON_BIN`）以 `cwd=work_dir` 运行每轮代码，强制 `MPLBACKEND=Agg`、`TMPDIR=work_dir`、`HF_HUB_OFFLINE=1`；超时则杀整个进程组。**但它不是安全沙箱**：子进程继承完整 `os.environ`、同一用户权限、文件系统和网络可达性；`HF_HUB_OFFLINE` 只影响 Hugging Face Hub，不阻止 `requests` 等任意网络访问。提示词虽然禁止联网和安装包，但那不是强制隔离。不要对不可信代码直接运行；生产使用应放进容器/低权限用户/受控网络。
- **渲染图收集**：优先取约定文件 `output.png`；否则从本轮新出现的 `.png/.jpg/.jpeg/.webp/.bmp/.svg` 图片中取最新者（因此代码实际用的是 `PIL.Image.verify`，`.svg` 这类 PIL 打不开的候选会被判无效）。执行成功但图损坏/为空会降级为失败（`phase="render"`），不参与奖励也不回灌。
- **图像尺寸处理**：为防 RL 生成超大 matplotlib 图导致视觉 token 爆掉，AgentLoop 把模型可见图像归一化到 `V2CODE_MAX_IMAGE_PIXELS` 像素以内，超过 `V2CODE_MAX_IMAGE_ASPECT` 的长条图中心裁剪长边（`normalize_image`）；PIL 的 `MAX_IMAGE_PIXELS` 炸弹保护被显式关闭，依赖下游尺寸处理。新建/回灌图片时如果打不开，只保留文本 observation。
- **奖励字段的语义陷阱**：`v2code_best_sim` 是历史诊断字段，`reward_score` 的相似度项来自最后一次成功渲染（见上）。模块顶部注释还残留“best-over-rounds”的描述，与实现不一致；以 `agent_loop.py` 的 reward 计算和 `reward_breakdown` 为准。仓库里 `demo_trajectory.py` 的固定 Markdown 文案也存在旧的 0.3/0.7 权重说明。
- **奖励不是纯 CLIP**：默认是 DINOv2 + SSIM + ink guard；README/变量名中的 CLIP 是历史命名。切换 `clip` 后端时需改 `SIM_MODEL_PATH` 并重新校准 `EMB_FLOOR`。
- **轨迹/在线适配器的近似性**：`OpenAICompatServerManager` 重新渲染 `loop.conversation`、剥掉 think 块后用 tokenizer 重编码文本，不携带 logprobs，也不保证和 verl 的 token-in/token-out 采样严格一致。它适合冒烟/演示，不应被当作 token 级 rollout 一致性验证；正式评估仍应以 verl 的验证协议为准。在线脚本默认设备/服务参数和官方实现都可能随环境变化。
- **依赖与兼容性**：没有 requirements/lock；verl 的 experimental AgentLoop API 没有版本 pin；vLLM 只在内网镜像注释中给了 0.13.0，transformers 的 `get_image_features` 返回结构做了兼容。不要把本目录直接镜像到不同版本组合上。`test_agent_loop.py` 虽不启动 vLLM，但仍需要完整 verl、真实多模态 processor 和本地相似度模型权重。
- **数据和模型**：仓库不带 parquet、参考图、模型权重或预训练 checkpoint。`spec` 模式是模板化合成图表，只覆盖 8 种类型；`v2code-images` 是真实图片但无 ground-truth 代码，评价依赖图像相似度，不等价于精确代码正确性。图片路径在 parquet 中是绝对路径，搬目录会失效。
- **训练/评估协议细节**：`run_grpo.sh` 的 `val_kwargs` 使用贪心、`n=1`；`eval_v2code.py` 也使用贪心但每次通过 chat-completions 重建对话。judge 在默认的 VAL_ONLY 模式下只在 verl 验证传 `__validate__` 时运行；独立 eval 默认不运行它。judge 或相似度计算异常都设计为不打断 rollout，但这意味着错误指标可能被静默记为 0/error。
- **作者环境残留**：`run_grpo.sh` 禁用了 PyTorch expandable segments（注释提到与 vLLM async sleep/wake 不兼容），`deploy_vllm_100.sh` 还记录了某块故障 GPU 等机器特定状态；这些不应视为通用要求。`plot_dynamics.py` 和 `watchdog_step100.sh` 依赖没有分发的作者日志与旧路径。`watchdog` 中的检查点目录名与 `run_grpo.sh` 的 `CKPT_DIR` 也不同，直接复用前必须核对。

## 使用前必须修改的地方

这个目录中**没有发现真实可用的密钥或 token**；但存在私有网络地址、SSH host、内部存储路径和作者机器的环境假设。公开复用前建议全局搜索并替换：

| 文件 | 需要处理的内容 |
|---|---|
| `run_grpo.sh` | `ROOT`、`DATA_DIR`、`CKPT_DIR`、所有 cache/HF/TMPDIR、模型路径、`V2CODE_WORKDIR_ROOT`、judge log、`VERL_FILE_LOGGER_PATH`；硬编码的 conda 安装路径与 `conda activate sft35rl`；第 56 行注释中的 judge 启动路径 |
| `v2code_rl/config.py` | `V2CODE_WORKDIR_ROOT` 与 `V2CODE_JUDGE_LOG_DIR` 的默认内部路径 |
| `preprocess_v2code.py` | `--image-root` 的默认内部图片池路径 |
| `calibrate_reward.py` | `IMG_ROOT` 内部路径；`variant_paths` 写到硬编码临时目录 |
| `test_agent_loop.py`、`test_agent_loop_online.py`、`demo_trajectory.py`、`eval_v2code.py`、`verify_visual_tokens.py` | 默认模型/检查点路径；在线脚本默认 base URL 为作者内网；`V2CODE_TEST_MODEL` / `V2CODE_VLM` 的默认值 |
| `deploy_vllm_100.sh` | 私有内网地址的远程 SSH 主机（`root@<private-host>` 形式）、远程共享存储挂载与模型路径、端口，以及 Docker 镜像/GPU 假设 |
| `plot_dynamics.py`、`watchdog_step100.sh` | 内部日志目录、检查点目录、进程名、`nvidia-smi` 假设；输入文件未随仓库提供 |

建议把上述默认值都改成环境变量或命令行参数，至少在上游公开版中只保留 `/path/to/...` 占位符。`JUDGE_API_KEY="EMPTY"`、`Authorization: Bearer EMPTY` 只是本地 vLLM 服务的占位值，不是 secret；如果接自建 judge 服务，应通过自己的 secret 管理方式注入，不要把真实 key 写回这些脚本。
