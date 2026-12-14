# 黑盒环境下的模型窃取攻击

对应课件 **第 10 章 10.4 实践作业：黑盒环境下的模型窃取攻击**。

目标模型（victim）是一个 ImageNet 预训练、在 CIFAR-10 上微调的 ResNet-18。攻击者拿不到它的参数和结构，只能把图片喂进去、拿回预测类别（硬标签），用这些标签从头训练一个替代模型，看能"偷"到多少。

## 攻击流程

![攻击流程](outputs/figures/00_pipeline.png)

上半部分是模型所有者：用数据集训练目标模型，然后部署成黑盒服务。
下半部分是攻击者：拿自己的图片去查询，只拿到类别编号，用这些（图片，标签）训练替代模型，最后评估偷到了多少。

## 目录结构

按"配置 → 数据 → 模型 → 训练 → 攻击 → 评估 → 可视化"分层，每个文件只做一件事：

```
model_steal/
├─ run_all.py              主程序（唯一的入口，负责串流程）
├─ configs/
│  └─ default.json         所有超参数，改这里不用动代码
├─ src/
│  ├─ config.py            配置加载（dataclass）
│  ├─ data.py              数据集加载、MNIST 补边转三通道、合并、DataLoader
│  ├─ models.py            模型构建（timm ResNet-18，含 CIFAR 版 stem）
│  ├─ train.py             通用训练循环（优化器、AMP、余弦退火、数据增强）
│  ├─ attack.py            攻击核心：黑盒查询 + training_knockoff
│  ├─ evaluate.py          评估指标（accuracy / fidelity / 混淆矩阵）
│  ├─ plots.py             结果图
│  └─ diagram.py           流程图
├─ tools/
│  └─ audit_report.py      核对报告里的数字是否都有实测出处
├─ outputs/                主实验产物（图、指标、日志、模型）
├─ outputs_merged/         对照实验产物
└─ reports/                实验报告 md / pdf
```

每个模块的职责边界很清楚：`attack.py` 只关心"怎么查询、怎么用查询结果训练"，
`train.py` 只提供通用的训练循环，两边不互相依赖。

## 环境

| 项目 | 版本 |
|---|---|
| Python | 3.12.4 |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| timm | 1.0.31 |
| GPU | RTX 3060 12G |

课件写的是 PyTorch 1.11.0 + timm 0.6.0，实际用的是更新版本，接口一致。

安装要点：

1. **pip 直连 PyPI 会超时**，改用清华源：`-i https://pypi.tuna.tsinghua.edu.cn/simple`
2. **HuggingFace 直连不通**，timm 的预训练权重需要 `set HF_ENDPOINT=https://hf-mirror.com`
   （代码里已默认设置）
3. CUDA 版 torch 只在 `download.pytorch.org` 有，单线程约 280 KB/s，
   2.4 GB 的包建议多线程分段下载（`scripts/dl_threaded.py`）
4. **torch 2.9.1 在本机会加载失败**（`c10.dll` 初始化错误，CPU 版同样），
   换 2.6.0+cu124 正常

## 运行

```powershell
# 主实验（GPU 约 25 分钟）
..\env\steal\Scripts\python.exe run_all.py

# 对照实验：victim 也在 MNIST 上训练过
..\env\steal\Scripts\python.exe run_all.py --victim-data merged --outdir outputs_merged

# 快速自检（2 分钟，指标很低，只验证流程通）
..\env\steal\Scripts\python.exe run_all.py --quick
```

数据默认放在 `../data/steal/cifar10.npz` 和 `../badnets_mnist/data/mnist.npz`，
找不到时可以用 `--cifar` / `--mnist` 指定。

## 两个关键实现细节

**1. CIFAR 版 stem。** timm 的 ResNet-18 用 7×7 步长 2 卷积 + 最大池化，那是给 224×224 设计的；
直接用在 32×32 上，特征图会被压到 8×8，信息损失很大。实测同样 15 轮，
原版 stem 只有 0.754，换成 3×3 步长 1 卷积并去掉池化后能到 0.900。
`models.build_model` 里的 `cifar_stem` 开关控制这个改动。

**2. 混合精度。** 换 stem 后特征图变大、训练慢了约 5 倍，用 AMP（fp16 前向/反向 + fp32 主权重）
把速度补回来，实测 18.8 秒/轮（5 万张、batch 256）。

## 指标说明

* **accuracy**：替代模型和真实标签的一致率
* **fidelity**：替代模型和目标模型输出的一致率，衡量"偷得像不像"

两者要分开看。比如 target 本身不会 MNIST，替代模型在 MNIST 上 accuracy 只会有 0.1，
但 fidelity 可能很高——说明它确实学到了目标模型的行为，只是目标模型本身就不认识手写数字。

## 结果

**目标模型（victim）**：CIFAR-10 测试集 **0.9058**，MNIST 0.1080，合并集 0.5069。

**替代模型（主实验，victim 只认识 CIFAR-10）**：

| 查询次数 | CIFAR 准确率 | CIFAR+MNIST | MNIST | CIFAR fidelity |
| --- | --- | --- | --- | --- |
| 10,000 | 0.5473 | 0.3236 | 0.0999 | 0.5598 |
| 20,000 | 0.6750 | 0.3872 | 0.0994 | 0.6882 |
| 30,000 | 0.7335 | 0.4169 | 0.1002 | 0.7529 |
| 40,000 | 0.7766 | 0.4393 | 0.1020 | 0.7934 |
| 50,000 | 0.8045 | 0.4544 | 0.1043 | 0.8191 |

对照实验（victim 也训练过 MNIST）的结果在 `outputs_merged/`，完整分析见报告。
