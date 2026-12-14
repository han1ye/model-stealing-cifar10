"""攻击：黑盒查询 + 训练替代模型

这是整个项目的核心。对应课件 10.4 第 46 页的 training_knockoff。

攻击者的能力边界：
    能查询 victim，拿到硬标签（类别编号）
    拿不到概率、梯度、参数、结构
所以替代模型的训练数据只有（图片，victim 给的标签），没有任何真实标签参与。
"""

from __future__ import annotations

import time

import torch

from .config import ModelConfig
from .data import make_loader, normalize
from .train import fit_classifier


@torch.no_grad()
def query_victim(victim, pool_x: torch.Tensor, indices: torch.Tensor,
                 batch_size: int = 256, device="cpu") -> torch.Tensor:
    """黑盒查询：返回预测类别（硬标签）。"""
    victim.eval()
    out = []
    for i in range(0, len(indices), batch_size):
        idx = indices[i:i + batch_size]
        xb = normalize(pool_x[idx]).to(device, non_blocking=True)
        out.append(victim(xb).argmax(1).cpu())
    return torch.cat(out)


def training_knockoff(victim, knockoff, num_queries: int, pool_x: torch.Tensor,
                      cfg: ModelConfig, device="cpu", seed: int = 0,
                      batch_size: int = 128, log=print, tag: str = "") -> dict:
    """在给定查询预算下偷一个替代模型。"""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(pool_x), generator=g)[:num_queries]

    t0 = time.time()
    labels = query_victim(victim, pool_x, idx, device=device)
    query_time = time.time() - t0
    log(f"    [knockoff] 查询 {num_queries:,} 张，耗时 {query_time:.1f}s")

    loader = make_loader(pool_x[idx], labels, batch_size=batch_size,
                         shuffle=True, seed=seed)
    hist = fit_classifier(knockoff, loader, cfg, device, log=log, tag=tag or f"{num_queries//1000}k")

    return {
        "num_queries": num_queries,
        "history": hist,
        "query_time": query_time,
        "train_time": time.time() - t0 - query_time,
        "queried_labels": labels,
    }
