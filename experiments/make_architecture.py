# -*- coding: utf-8 -*-
"""Generate the architecture figure for the final low-resource RAG paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(11.0, 5.0))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.2)
ax.axis("off")


def box(x, y, w, h, text, fc="#FFFFFF", ec="#444444", fs=9, bold=False, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, weight="bold" if bold else "normal", linespacing=1.35)


def arrow(x1, y1, x2, y2, color="#333333", lw=1.3, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", color=color,
                                 lw=lw, linestyle=ls, mutation_scale=13))


# input
box(0.20, 4.10, 1.95, 0.85, "输入\n孟加拉语问题 + 4 选项", "#E8F1FB", bold=True)
# retrieval views
box(2.55, 3.75, 2.55, 1.2,
    "多视图证据检索\nE5 查询–英文证据\nE5 查询–孟加拉语证据\n选项–证据相似度 · BM25", "#FDF2E9")
# feature matrix
box(5.50, 3.86, 1.65, 0.96, "5×488\n候选证据特征", "#F5F0FA")
# calibration
box(7.55, 3.75, 2.35, 1.2, "FS-Cal 小样本特征校准\n逐查询 z-score 标准化\n五维线性排序器", "#EAF7EA", bold=True)
# seeds
box(0.20, 2.35, 1.95, 0.85, "原始视图 Top-3\n种子节点", "#E8F1FB")
# graph search
box(2.55, 2.05, 2.55, 1.45, "证据图路径搜索\nA*：g+λ·h 最佳优先\nMCTS：UCB1 + 模拟\nTop-3 可解释证据路径", "#FFFFFF", bold=True)
# generation
box(5.50, 2.15, 2.25, 1.15, "DeepSeek API RAG\nB0 无证据 · B1 BM25\nB2旧E5 / B2new新证据", "#FFF2CC")
# verification
box(8.15, 2.05, 2.55, 1.35, "事实一致性门控\n证据 → 支持 / 不支持\nB3-S：不支持则拒答", "#E2F0D9", bold=True)
# output
box(5.50, 0.45, 5.20, 1.0, "最终输出：证据路径 + 答案选项（或 ABSTAIN）\n附带一致性标记与可核验证据，不输出无证据猜测",
    "#1F4E79", ec="#1F4E79", fs=9.5, bold=True, tc="white")
# calibr score arrow to search
box(4.15, 3.15, 1.10, 0.36, "校准分数", "#FFFFFF", ec="#999999", fs=8)
# arrows
arrow(2.15, 4.55, 2.55, 4.45)
arrow(5.10, 4.35, 5.50, 4.35)
arrow(7.15, 4.35, 7.55, 4.35)
arrow(8.70, 3.75, 8.70, 3.40)
arrow(1.18, 4.10, 1.18, 3.20)
arrow(2.15, 2.78, 2.55, 2.78)
arrow(5.10, 2.78, 5.50, 2.78)
arrow(7.75, 2.78, 8.15, 2.78)
arrow(5.10, 2.30, 5.50, 2.40, ls="--")
arrow(4.70, 3.51, 4.70, 3.51)
# labels
ax.text(0.25, 3.68, "原始检索视图", fontsize=7.5, color="#555555")
ax.text(7.62, 3.55, "逐查询校准 + 学习融合权重", fontsize=7.5, color="#555555")
ax.text(2.62, 1.72, "路径 = 种子 → 图邻居证据（可回溯）", fontsize=7.5, color="#555555")
ax.text(8.20, 1.72, "答案必须被证据支持，否则拒答", fontsize=7.5, color="#555555")
ax.text(5.25, 1.58, "生成与校验：DeepSeek 同模型真实 API 重跑（794 次调用，温度 0）", fontsize=7.0, color="#555555")
arrow(6.62, 2.15, 8.15, 2.15, ls="--")
plt.tight_layout(pad=0.3)
out = r"C:\Users\55305\Documents\deepseek-harness\default-workspace\final_lowres_rag\experiments\figures\architecture.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
