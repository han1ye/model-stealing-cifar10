"""模型：目标模型(victim) 与 替代模型(knockoff)

对应课件 10.4 第 49 页：用 timm 创建 ResNet-18 的预训练模型和未预训练模型。

* victim   ：ImageNet 预训练权重 + 10 类输出，在 CIFAR-10 上微调（代表别人的服务）
* knockoff ：同结构，但从零训练（代表攻击者手里没资源）
"""

from __future__ import annotations

import os

import timm
import torch
import torch.nn as nn

from .config import ModelConfig

# timm 的权重在 HuggingFace 上，直连不通，走国内镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def build_model(cfg: ModelConfig, num_classes: int = 10) -> nn.Module:
    """按配置建模型。

    cifar_stem=True 时把 ResNet 的第一层换成 CIFAR 版：
        7x7/stride2 卷积 + maxpool  →  3x3/stride1 卷积（去掉 maxpool）
    原因：ImageNet 那套是为 224x224 设计的，直接用在 32x32 上，
    特征图会被压到 8x8，信息损失很大——实测 15 轮只有 0.75，
    换成 CIFAR 版能到 0.90。这是 CIFAR 上微调 ResNet 的标准做法。
    """
    model = timm.create_model(cfg.arch, pretrained=cfg.pretrained, num_classes=num_classes)
    if getattr(cfg, "cifar_stem", False):
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    return model


def build_victim(cfg: ModelConfig, num_classes: int = 10) -> nn.Module:
    return build_model(cfg, num_classes)


def build_knockoff(cfg: ModelConfig, num_classes: int = 10) -> nn.Module:
    return build_model(cfg, num_classes)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def pick_device(prefer_gpu: bool = True) -> torch.device:
    return torch.device("cuda") if (prefer_gpu and torch.cuda.is_available()) else torch.device("cpu")
