"""Prompts and parsing for the visual2code ReAct loop."""

from __future__ import annotations

import re

# fixed render filename convention: the system prompt requires every program
# to save its final image to ./output.png (collect_render falls back to
# scanning for new image files in case the model used another name)
OUTPUT_IMAGE_NAME = "output.png"

SYSTEM_PROMPT = """你是一个严谨的 Python 可视化编程专家，任务是**看图写代码**：根据参考图和任务要求，编写能渲染出与参考图高度一致的图像的 Python 代码。

## 工作流程（ReAct）
1. Thinking：先用 1-2 句话分析参考图的图表类型、布局、颜色、坐标轴、图例、标注等关键要素。
2. Coding：输出**完整可运行**的 Python 代码，用 ```python 代码块包裹。
3. 代码会被真实执行，你会收到执行结果（stdout/报错/渲染图）作为下一条 user 消息，据此逐轮修改代码。
4. 当确认渲染结果与参考图高度一致时，输出最终答案（一段简短说明，**不要**再包含代码块）。

## 代码规则
- 使用 matplotlib 绘图，必须以 `matplotlib.use("Agg")` 开头（禁止 plt.show()、input() 等交互）。
- **必须**把最终渲染结果保存为当前目录下的 `output.png`（例如 `plt.savefig("output.png", dpi=150, bbox_inches="tight")`）。
- 数据、颜色、标签、标题、图例等尽量贴近参考图；数值未知时可按视觉比例合理估计。
- 只能使用环境中已安装的库（matplotlib/numpy 等），不要 pip 安装依赖，不要访问网络。
- 代码要自包含：每一轮都输出完整的程序（不是补丁）。"""

NO_CODE_FORMAT_OBS = (
    "格式错误：本轮输出中没有找到 ```python 代码块。"
    "请先简要思考，然后输出完整可运行的 Python 代码（用 ```python 包裹），并把渲染结果保存为 output.png。"
)

OBS_TEMPLATE = """环境观察（第 {round} 轮）：
{observation}{clip_line}

请根据以上结果继续：若渲染结果已与参考图高度一致，直接输出最终答案（不要代码块）；否则修改并重新输出完整代码。"""


CODE_PATTERN = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """Return the last non-empty ```python``` block, or '' if absent.

    A generation truncated mid-block (per-turn token cap) has no closing
    fence; treat the trailing open fence as code so the sandbox can run it
    and give real feedback instead of a format-error loop.
    """
    t = strip_think(text)
    blocks = [b.strip() for b in CODE_PATTERN.findall(t)]
    blocks = [b for b in blocks if b]
    if blocks:
        return blocks[-1]
    i = t.rfind("```")
    if i == -1:
        return ""
    tail = re.sub(r"^[ \t]*(?:python|py)?[ \t]*\n?", "", t[i + 3:], count=1)
    return tail.strip()

_THINK_PATTERN = re.compile(r"<mm:think>.*?</mm:think>|<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove reasoning blocks from model output before code extraction."""
    return _THINK_PATTERN.sub("", text)


def format_clip_line(sim: dict | float | None) -> str:
    if sim is None:
        return ""
    if isinstance(sim, dict):
        return (
            f"\n当前渲染与参考图相似度：{sim['sim']:.4f}"
            f"（结构 {sim['emb_rescaled']:.3f} / SSIM {sim['ssim']:.3f}）"
        )
    return f"\n当前渲染与参考图的 CLIP 相似度：{sim:.4f}"
