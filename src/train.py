"""通用训练循环

victim 和 knockoff 用的是同一套训练/验证代码，只是优化器和数据不同，
所以抽成一个 fit_classifier，两边复用。
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
from torchvision.transforms import v2

from .config import ModelConfig
from .data import normalize

#: 训练时的数据增强（随机裁剪 + 水平翻转，CIFAR-10 上的常规操作）
TRAIN_AUG = v2.Compose([
    v2.RandomCrop(32, padding=4),
    v2.RandomHorizontalFlip(),
])


def make_optimizer(model: nn.Module, cfg: ModelConfig):
    if cfg.optimizer.lower() == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                               weight_decay=cfg.weight_decay, nesterov=True)
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _prepare_batch(xb: torch.Tensor, augment: bool) -> torch.Tensor:
    xb = xb.to(dtype=torch.uint8)
    if augment:
        x = TRAIN_AUG(xb.float().div(255.0))
        mean = x.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = x.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        return (x - mean) / std
    return normalize(xb)


def run_epoch(model, loader, optimizer, criterion, device, train: bool = True,
              augment: bool = False, scaler=None):
    """跑一个 epoch。

    有 GPU 时用混合精度（AMP）：前向/反向用 fp16，主权重还是 fp32，
    速度大约快一倍，精度基本不掉。
    """
    model.train(train)
    total, correct, n = 0.0, 0, 0
    use_amp = device.type == "cuda"
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            yb = yb.to(device, non_blocking=True)
            xb = _prepare_batch(xb, augment and train).to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(xb)
                loss = criterion(out, yb)
            if train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total += loss.item() * yb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            n += yb.size(0)
    return total / max(n, 1), correct / max(n, 1)


def fit_classifier(model, loader, cfg: ModelConfig, device, log=print,
                   tag: str = "model") -> list[dict]:
    """训练若干个 epoch，返回每个 epoch 的 loss / 准确率。

    用于：训练目标模型（tag="victim"）、训练替代模型（tag="knockoff"）。
    """
    opt = make_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    hist = []
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        loss, acc = run_epoch(model, loader, opt, crit, device,
                              train=True, augment=cfg.augment, scaler=scaler)
        sched.step()
        hist.append({"epoch": ep, "loss": loss, "acc": acc})
        log(f"    [{tag}] epoch {ep:2d}/{cfg.epochs}  loss {loss:.4f}  "
            f"acc {acc:.4f}  ({time.time()-t0:.0f}s)")
    return hist
