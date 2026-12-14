"""评估：准确率与一致率

每个测试集算三个数：
    accuracy        替代模型 vs 真实标签
    fidelity        替代模型 vs 目标模型输出（衡量"偷得像不像"）
    victim_accuracy 目标模型 vs 真实标签（参考上限）
"""

from __future__ import annotations

import torch

from .data import normalize


@torch.no_grad()
def predict(model, x_uint8: torch.Tensor, batch_size: int = 256, device="cpu") -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch_size):
        xb = normalize(x_uint8[i:i + batch_size]).to(device, non_blocking=True)
        out.append(model(xb).argmax(1).cpu())
    return torch.cat(out)


def testing_knockoff(victim, knockoff, test_sets: dict, device="cpu") -> dict:
    """对应课件 10.4 第 47 页的 testing_knockoff。"""
    result = {}
    for name, (x, y) in test_sets.items():
        pred_k = predict(knockoff, x, device=device)
        pred_v = predict(victim, x, device=device)
        result[name] = {
            "n": int(len(x)),
            "accuracy": (pred_k == y).float().mean().item(),
            "fidelity": (pred_k == pred_v).float().mean().item(),
            "victim_accuracy": (pred_v == y).float().mean().item(),
        }
    return result


@torch.no_grad()
def confusion(pred: torch.Tensor, y: torch.Tensor, n_cls: int = 10) -> torch.Tensor:
    cm = torch.zeros(n_cls, n_cls, dtype=torch.int64)
    for t, p in zip(y.view(-1), pred.view(-1)):
        cm[int(t), int(p)] += 1
    return cm
