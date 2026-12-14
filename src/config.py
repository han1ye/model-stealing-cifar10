"""配置加载

把超参数从代码里拿出来，统一放在 configs/*.json。
好处是换实验只改配置，不用动代码；也方便老师一眼看到所有设置。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields


@dataclass
class DataConfig:
    cifar_path: str = ""
    mnist_path: str = ""
    batch_size: int = 128
    num_workers: int = 0


@dataclass
class ModelConfig:
    arch: str = "resnet18"
    pretrained: bool = True
    cifar_stem: bool = True
    epochs: int = 40
    optimizer: str = "sgd"
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    augment: bool = True
    budgets: list[int] = field(default_factory=lambda: [10000, 50000])


@dataclass
class Config:
    seed: int = 0
    outdir: str = "outputs"
    victim_data: str = "cifar"
    data: DataConfig = field(default_factory=DataConfig)
    victim: ModelConfig = field(default_factory=ModelConfig)
    knockoff: ModelConfig = field(
        default_factory=lambda: ModelConfig(pretrained=False, optimizer="adamw",
                                            lr=1e-3, label_smoothing=0.0))


def _fill(obj, kv: dict):
    """把 json 里的字段填进 dataclass，忽略带下划线的注释键。"""
    valid = {f.name for f in fields(obj)}
    for k, v in kv.items():
        if k.startswith("_") or k not in valid:
            continue
        setattr(obj, k, v)


def load_config(path: str | None = None, overrides: dict | None = None) -> Config:
    cfg = Config()
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        # 顶层只填标量字段；data/victim/knockoff 是嵌套配置，单独填，
        # 否则会把 dataclass 实例覆盖成普通 dict
        _fill(cfg, {k: v for k, v in raw.items() if not isinstance(v, dict)})
        _fill(cfg.data, raw.get("data", {}))
        _fill(cfg.victim, raw.get("victim", {}))
        _fill(cfg.knockoff, raw.get("knockoff", {}))
    for k, v in (overrides or {}).items():
        if v is not None:
            setattr(cfg, k, v)
    return cfg
