"""流程图：直观说明"谁有什么权限、数据怎么流动"

生成 outputs/figures/00_pipeline.png，报告和 README 都会引用它。
用 matplotlib 画方框和箭头，不依赖 graphviz。
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

_FONT_READY = False


def _setup_font() -> None:
    global _FONT_READY
    if _FONT_READY:
        return
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Microsoft YaHei", "SimHei", "SimSun"):
        if cand in names:
            plt.rcParams["font.sans-serif"] = [cand]
            break
    plt.rcParams["axes.unicode_minus"] = False
    _FONT_READY = True


def _box(ax, x, y, w, h, text, fc="#E8F0F7", ec="#3E6D9C", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.2, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.5)


def _arrow(ax, p1, p2, style="-|>", color="#3E6D9C", lw=1.4, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def plot_pipeline(path: str) -> None:
    _setup_font()
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- 分区：模型所有者 / 攻击者 ----
    ax.add_patch(FancyBboxPatch((0.015, 0.60), 0.97, 0.35,
                                boxstyle="round,pad=0.008", linewidth=1.0,
                                edgecolor="#B7C9DC", facecolor="#F7FAFD", linestyle="--"))
    ax.text(0.03, 0.925, "① 模型所有者（训练并部署）", fontsize=11, color="#2F5C8A",
            fontweight="bold")
    ax.add_patch(FancyBboxPatch((0.015, 0.06), 0.97, 0.50,
                                boxstyle="round,pad=0.008", linewidth=1.0,
                                edgecolor="#E0B7B7", facecolor="#FDF7F7", linestyle="--"))
    ax.text(0.03, 0.525, "② 攻击者（只能查询，看不到参数和结构）", fontsize=11,
            color="#A34A4A", fontweight="bold")

    # ---- 第一行：数据 → 训练 → 部署 ----
    _box(ax, 0.05, 0.66, 0.20, 0.19, "数据集\nCIFAR-10（5 万张）")
    _box(ax, 0.31, 0.66, 0.26, 0.19,
         "训练目标模型 victim\nResNet-18\nImageNet 预训练 + 微调", fc="#DCEBF8", bold=True)
    _box(ax, 0.63, 0.66, 0.24, 0.19, "部署为黑盒服务\n只返回预测类别", fc="#DCEBF8")
    _arrow(ax, (0.25, 0.755), (0.31, 0.755))
    _arrow(ax, (0.57, 0.755), (0.63, 0.755))

    # ---- 第二行：查询 → 标签 → 训练替代模型 → 评估 ----
    _box(ax, 0.05, 0.16, 0.18, 0.20, "攻击者查询池\nCIFAR-10 + MNIST\n共 11 万张")
    _box(ax, 0.28, 0.16, 0.19, 0.20, "黑盒查询\n拿到硬标签\n(无概率/无梯度)")
    _box(ax, 0.52, 0.16, 0.20, 0.20, "训练替代模型\nknockoff（从零）", fc="#FBE3E3", bold=True)
    _box(ax, 0.77, 0.16, 0.19, 0.20, "评估\naccuracy / fidelity")

    _arrow(ax, (0.23, 0.26), (0.28, 0.26), color="#A34A4A")
    _arrow(ax, (0.47, 0.26), (0.52, 0.26), color="#A34A4A")
    _arrow(ax, (0.72, 0.26), (0.77, 0.26), color="#A34A4A")

    # 查询请求：从"黑盒服务"向下指向"黑盒查询"
    _arrow(ax, (0.78, 0.66), (0.40, 0.40), color="#8C5A9E", lw=1.6, ls=(0, (5, 3)))
    ax.text(0.575, 0.545, "查询请求", fontsize=9, color="#8C5A9E", rotation=-34)

    # 循环：评估不达标 → 加查询继续（走方框下方，避免和查询箭头打架）
    _arrow(ax, (0.865, 0.16), (0.865, 0.105), color="#A34A4A", lw=1.0)
    _arrow(ax, (0.865, 0.105), (0.375, 0.105), color="#A34A4A", lw=1.0, style="-")
    _arrow(ax, (0.375, 0.105), (0.375, 0.16), color="#A34A4A", lw=1.0)
    ax.text(0.62, 0.075, "效果不够 → 加大查询预算，重训", fontsize=8.5, color="#A34A4A")

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
