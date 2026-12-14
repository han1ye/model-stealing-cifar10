"""画图：查询次数-准确率曲线（对应课件图 10-10）、样本示意、混淆矩阵、训练曲线"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

_FONT = None


def _setup_font() -> bool:
    global _FONT
    if _FONT is not None:
        return _FONT
    for name in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            _FONT = True
            return True
    _FONT = False
    return False


def _t(cn: str, en: str) -> str:
    return cn if _setup_font() else en


def plot_query_curve(rows: list[dict], path: str) -> None:
    """主图：横轴查询次数，纵轴准确率，三条线对应三个测试集。"""
    _setup_font()
    queries = [r["num_queries"] for r in rows]
    sets = ["CIFAR", "CIFAR+MNIST", "MNIST"]

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for name in sets:
        ys = [r["metrics"][name]["accuracy"] for r in rows]
        ax.plot(queries, ys, marker="o", label=name)
        for x, y in zip(queries, ys):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=7)
    ax.set_xlabel(_t("查询次数 Number of Queries", "Number of Queries"))
    ax.set_ylabel(_t("测试准确率 Test Accuracy", "Test Accuracy"))
    ax.set_title(_t("替代模型在不同查询次数下的准确率",
                    "Number of Queries vs Test Accuracy of Different Test Datasets"))
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fidelity_curve(rows: list[dict], path: str) -> None:
    """补充图：替代模型与被窃模型的一致率（论文里更常用 fidelity）。"""
    _setup_font()
    queries = [r["num_queries"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for name in ("CIFAR", "CIFAR+MNIST", "MNIST"):
        ax.plot(queries, [r["metrics"][name]["fidelity"] for r in rows],
                marker="s", label=f"{name} fidelity")
    ax.set_xlabel(_t("查询次数", "Number of Queries"))
    ax.set_ylabel(_t("与目标模型的一致率", "Fidelity to victim"))
    ax.set_title(_t("替代模型对目标模型的模仿程度",
                    "Fidelity between knockoff and victim"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_pool_samples(pool_x, pool_y, path: str, n: int = 10) -> None:
    """展示攻击者手里的查询池长什么样（CIFAR 和 MNIST 混在一起）。"""
    _setup_font()
    fig, axes = plt.subplots(2, n, figsize=(1.15 * n, 2.9))
    idx = np.linspace(0, len(pool_x) - 1, 2 * n).astype(int)
    for k, i in enumerate(idx):
        ax = axes[k // n, k % n]
        img = pool_x[i].numpy().transpose(1, 2, 0)
        ax.imshow(img)
        ax.set_title(str(int(pool_y[i])), fontsize=9)
        ax.axis("off")
    fig.suptitle(_t("攻击者的查询池（CIFAR-10 与 MNIST 混合）",
                    "Attack query pool (CIFAR-10 + MNIST)"), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_knockoff_curves(rows: list[dict], path: str) -> None:
    """各查询预算下，替代模型训练过程中的拟合率变化。"""
    _setup_font()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for r in rows:
        ep = [h["epoch"] for h in r["history"]]
        ax.plot(ep, [h["acc"] for h in r["history"]],
                marker=".", label=f"{r['num_queries']//1000}k")
    ax.set_xlabel("epoch")
    ax.set_ylabel(_t("对查询标签的拟合率", "fit rate on queried labels"))
    ax.set_title(_t("替代模型的训练曲线", "Knockoff training curves"))
    ax.grid(alpha=0.3)
    ax.legend(title=_t("查询数", "queries"), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: str, classes: list[str]) -> None:
    _setup_font()
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel(_t("预测类别", "predicted"))
    ax.set_ylabel(_t("真实类别", "true"))
    ax.set_title(_t("替代模型在 CIFAR-10 测试集上的混淆矩阵",
                    "Knockoff confusion matrix on CIFAR-10 test"))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=6,
                        color="white" if v > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_victim_curve(hist: list[dict], path: str) -> None:
    """目标模型自己的训练曲线（loss 和训练准确率）。"""
    _setup_font()
    fig, ax1 = plt.subplots(figsize=(7.4, 4.0))
    ep = [h["epoch"] for h in hist]
    ax1.plot(ep, [h["acc"] for h in hist], color="#4C78A8", marker=".",
             label=_t("训练准确率", "train accuracy"))
    ax1.set_xlabel("epoch")
    ax1.set_ylabel(_t("训练准确率", "train accuracy"), color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")
    ax1.set_ylim(0, 1.02)
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(ep, [h["loss"] for h in hist], color="#E45756", marker=".",
             label=_t("训练损失", "train loss"))
    ax2.set_ylabel(_t("训练损失", "train loss"), color="#E45756")
    ax2.tick_params(axis="y", labelcolor="#E45756")

    ax1.set_title(_t("目标模型（victim）的训练过程", "Victim training"))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_summary_table(rows: list[dict], path: str) -> None:
    _setup_font()
    cols = [_t("查询次数", "queries"), "CIFAR", "CIFAR+MNIST", "MNIST",
            _t("CIFAR fidelity", "CIFAR fid.")]
    cells = [[f"{r['num_queries']:,}",
              f"{r['metrics']['CIFAR']['accuracy']:.4f}",
              f"{r['metrics']['CIFAR+MNIST']['accuracy']:.4f}",
              f"{r['metrics']['MNIST']['accuracy']:.4f}",
              f"{r['metrics']['CIFAR']['fidelity']:.4f}"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.8, 0.5 * len(cells) + 1.3))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.7)
    for (r, c), cell in tb.get_celld().items():
        if r == 0:
            cell.set_facecolor("#E8F0F7")
            cell.set_text_props(weight="bold")
    ax.set_title(_t("不同查询预算下的替代模型表现", "Knockoff performance by query budget"),
                 fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
