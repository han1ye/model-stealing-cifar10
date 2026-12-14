"""数据：CIFAR-10 + MNIST

对应课件 10.4 第 50 页——两个数据集要做成统一格式再合并：
    * MNIST 28x28 灰度 → 四周补边到 32x32 → 复制成三通道
    * CIFAR-10 本来就是 32x32x3
合并后的图片作为攻击者的"查询池"，也用来做合并测试集。

内存里存 uint8（省内存），归一化在送进网络前按 batch 做。
"""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# ImageNet 归一化参数（目标模型的骨干是在 ImageNet 上预训练的）
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


# ------------------------------------------------------------------ 读取
def load_cifar(path: str):
    with np.load(path) as f:
        return f["x_train"], f["y_train"], f["x_test"], f["y_test"]


def mnist_to_32x3(x: np.ndarray) -> np.ndarray:
    """(N,28,28) 灰度 → (N,32,32,3)：补 2 像素黑边保持字形不变，再复制通道。"""
    if x.ndim == 3:
        x = x[..., None]
    out = np.zeros((x.shape[0], 32, 32, 3), dtype=np.uint8)
    out[:, 2:30, 2:30, :] = np.repeat(x, 3, axis=3)
    return out


def load_mnist(path: str):
    with np.load(path) as f:
        return (mnist_to_32x3(f["x_train"]), f["y_train"].astype("int64"),
                mnist_to_32x3(f["x_test"]), f["y_test"].astype("int64"))


# ------------------------------------------------------------------ 处理
def to_tensor(x: np.ndarray) -> torch.Tensor:
    """(N,H,W,C) uint8 → (N,C,H,W) uint8"""
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    x = x_uint8.float().div(255.0)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def make_loader(x_uint8: torch.Tensor, y: torch.Tensor, batch_size: int = 128,
                shuffle: bool = True, seed: int = 0, num_workers: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x_uint8, y), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=False, generator=g)


def build_pools(cifar_path: str, mnist_path: str, seed: int = 0):
    """返回 (查询池, 三个测试集)。

    查询池 = CIFAR-10 训练集 + MNIST 训练集（打乱）
    测试集 = CIFAR-10 / MNIST / 两者合并
    """
    cx, cy, ctx, cty = load_cifar(cifar_path)
    mx, my, mtx, mty = load_mnist(mnist_path)

    rng = np.random.RandomState(seed)
    pool_x = np.concatenate([cx, mx], axis=0)
    pool_y = np.concatenate([cy, my], axis=0)
    order = rng.permutation(len(pool_x))

    pool = (to_tensor(pool_x[order]), torch.from_numpy(pool_y[order].astype("int64")))
    tests = {
        "CIFAR": (to_tensor(ctx), torch.from_numpy(cty.astype("int64"))),
        "MNIST": (to_tensor(mtx), torch.from_numpy(mty.astype("int64"))),
        "CIFAR+MNIST": (to_tensor(np.concatenate([ctx, mtx])),
                        torch.from_numpy(np.concatenate([cty, mty]).astype("int64"))),
    }
    return pool, tests


def resolve_data_paths(cifar: str | None, mnist: str | None, here: str) -> tuple[str, str]:
    """找数据集：先看参数，再看几个常见位置。找不到就抛异常说明原因。"""
    def pick(*cands):
        for c in cands:
            if c and os.path.isfile(c):
                return c
        return None

    cifar = pick(cifar,
                 os.path.join(here, "data", "cifar10.npz"),
                 os.path.join(here, "..", "data", "steal", "cifar10.npz"))
    mnist = pick(mnist,
                 os.path.join(here, "data", "mnist.npz"),
                 os.path.join(here, "..", "badnets_mnist", "data", "mnist.npz"),
                 os.path.join(here, "..", "data", "mnist.npz"))
    if cifar is None:
        raise FileNotFoundError(
            "找不到 CIFAR-10。需要 cifar10.npz（含 x_train/y_train/x_test/y_test），"
            "用 --cifar 指定路径。")
    if mnist is None:
        raise FileNotFoundError("找不到 MNIST。需要 mnist.npz，用 --mnist 指定路径。")
    return cifar, mnist
