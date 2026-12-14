"""模型窃取攻击 —— 主程序

流程（对应课件 10.4）：
    1. 训练目标模型 victim
    2. 攻击者用黑盒查询拿到硬标签，按不同预算训练替代模型 knockoff
    3. 在三个测试集上评估 accuracy / fidelity
    4. 出图（含流程图）

用法：
    python run_all.py                          # 用 configs/default.json
    python run_all.py --quick                  # 小样本快速自检
    python run_all.py --victim-data merged     # 对照实验：目标模型也见过 MNIST
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch                                    # noqa: E402
import numpy as np                              # noqa: E402

from src import attack, data, diagram, evaluate, models, plots, train   # noqa: E402
from src.config import load_config              # noqa: E402


class Logger:
    """同时输出到屏幕和文件，日志可以直接截图进报告。"""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, "w", encoding="utf-8")

    def __call__(self, msg: str = ""):
        print(msg, flush=True)
        self.fh.write(str(msg) + "\n")
        self.fh.flush()

    def close(self):
        self.fh.close()


def parse_args():
    ap = argparse.ArgumentParser(description="黑盒模型窃取攻击复现")
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "default.json"))
    ap.add_argument("--outdir", default=None, help="输出目录（默认取配置文件里的值）")
    ap.add_argument("--victim-data", choices=["cifar", "merged"], default=None,
                    help="victim 训练数据：cifar=只有 CIFAR-10；merged=CIFAR+MNIST")
    ap.add_argument("--budgets", type=int, nargs="+", default=None)
    ap.add_argument("--epochs-victim", type=int, default=None)
    ap.add_argument("--epochs-knockoff", type=int, default=None)
    ap.add_argument("--cifar", default=None)
    ap.add_argument("--mnist", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="小样本快速自检")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config, overrides={
        "outdir": args.outdir,
        "victim_data": args.victim_data,
        "seed": args.seed,
    })
    if args.epochs_victim is not None:
        cfg.victim.epochs = args.epochs_victim
    if args.epochs_knockoff is not None:
        cfg.knockoff.epochs = args.epochs_knockoff
    if args.budgets is not None:
        cfg.knockoff.budgets = args.budgets
    if args.quick:
        cfg.victim.epochs = 2
        cfg.knockoff.epochs = 2
        cfg.knockoff.budgets = [2000, 4000]

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # 数据路径（支持自动搜索，找不到会给出明确提示）
    try:
        cifar_path, mnist_path = data.resolve_data_paths(
            args.cifar or cfg.data.cifar_path or None,
            args.mnist or cfg.data.mnist_path or None,
            HERE)
    except FileNotFoundError as e:
        print(f"[错误] {e}")
        return 1

    out = os.path.join(HERE, cfg.outdir)
    fig_dir = os.path.join(out, "figures")
    model_dir = os.path.join(out, "models")
    log_dir = os.path.join(out, "logs")
    for d in (fig_dir, model_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    log = Logger(os.path.join(log_dir, "run.log"))
    t_start = time.time()
    device = models.pick_device()

    log("=" * 76)
    log(" 黑盒环境下的模型窃取攻击")
    log(f" 开始时间 : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f" 设备     : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log(f" torch    : {torch.__version__}")
    log(f" 查询预算 : {cfg.knockoff.budgets}")
    log("=" * 76)

    # ---------------- 1. 数据 ----------------
    log("\n[1] 准备数据")
    pool, test_sets = data.build_pools(cifar_path, mnist_path, seed=cfg.seed)
    log(f"   查询池: {len(pool[0]):,} 张（CIFAR-10 训练集 + MNIST 训练集）")
    for name, (x, _) in test_sets.items():
        log(f"   测试集 {name:12s}: {len(x):,} 张")

    # ---------------- 2. 训练目标模型 ----------------
    log("\n[2] 训练目标模型 victim")
    victim = models.build_victim(cfg.victim).to(device)
    log(f"   结构 {cfg.victim.arch}，参数量 {models.count_params(victim):,}，"
        f"预训练={cfg.victim.pretrained}")

    if cfg.victim_data == "merged":
        vic_x, vic_y = pool
        log(f"   训练数据: CIFAR-10 + MNIST 合并（{len(vic_x):,} 张）")
    else:
        cx, cy, _, _ = data.load_cifar(cifar_path)
        vic_x, vic_y = data.to_tensor(cx), torch.from_numpy(cy.astype("int64"))
        log(f"   训练数据: CIFAR-10（{len(vic_x):,} 张）")
    if args.quick:
        vic_x, vic_y = vic_x[:5000], vic_y[:5000]

    vic_loader = data.make_loader(vic_x, vic_y, cfg.data.batch_size,
                                  shuffle=True, seed=cfg.seed)
    hist_victim = train.fit_classifier(victim, vic_loader, cfg.victim, device,
                                       log=log, tag="victim")
    torch.save(victim.state_dict(), os.path.join(model_dir, "victim.pt"))

    victim_acc = {}
    for name, (x, y) in test_sets.items():
        victim_acc[name] = float((evaluate.predict(victim, x, device=device) == y).float().mean())
        log(f"   测试 {name:12s}: 准确率 {victim_acc[name]:.4f}")

    # ---------------- 3. 黑盒窃取 ----------------
    log("\n[3] 窃取：按不同查询预算训练替代模型")
    results = []
    for budget in cfg.knockoff.budgets:
        log(f"\n  --- 查询预算 {budget:,} ---")
        torch.manual_seed(cfg.seed)
        knockoff = models.build_knockoff(cfg.knockoff).to(device)
        info = attack.training_knockoff(
            victim, knockoff, budget, pool[0], cfg.knockoff,
            device=device, seed=cfg.seed, batch_size=cfg.data.batch_size, log=log)

        metrics = evaluate.testing_knockoff(victim, knockoff, test_sets, device=device)
        for name, m in metrics.items():
            log(f"      {name:12s} accuracy {m['accuracy']:.4f}   "
                f"fidelity {m['fidelity']:.4f}")

        torch.save(knockoff.state_dict(), os.path.join(model_dir, f"knockoff_{budget//1000}k.pt"))
        results.append({"num_queries": budget, "history": info["history"],
                        "metrics": metrics, "query_time": info["query_time"],
                        "train_time": info["train_time"]})

    # ---------------- 4. 出图 ----------------
    log("\n[4] 生成图表")
    diagram.plot_pipeline(os.path.join(fig_dir, "00_pipeline.png"))
    plots.plot_query_curve(results, os.path.join(fig_dir, "01_queries_vs_accuracy.png"))
    plots.plot_fidelity_curve(results, os.path.join(fig_dir, "02_fidelity.png"))
    plots.plot_knockoff_curves(results, os.path.join(fig_dir, "03_knockoff_training.png"))
    plots.plot_pool_samples(pool[0], pool[1], os.path.join(fig_dir, "04_query_pool.png"))
    plots.plot_victim_curve(hist_victim, os.path.join(fig_dir, "05_victim_training.png"))
    plots.plot_summary_table(results, os.path.join(fig_dir, "06_summary_table.png"))

    best = max(results, key=lambda r: r["num_queries"])
    torch.manual_seed(cfg.seed)
    kk = models.build_knockoff(cfg.knockoff).to(device)
    kk.load_state_dict(torch.load(
        os.path.join(model_dir, f"knockoff_{best['num_queries']//1000}k.pt"), map_location=device))
    x, y = test_sets["CIFAR"]
    cm = evaluate.confusion(evaluate.predict(kk, x, device=device), y)
    plots.plot_confusion(cm.numpy(), os.path.join(fig_dir, "07_confusion_cifar.png"),
                         data.CIFAR_CLASSES)
    for f in sorted(os.listdir(fig_dir)):
        log(f"   [图] {f}")

    # ---------------- 5. 保存 ----------------
    metrics = {
        "config": {"seed": cfg.seed, "victim_data": cfg.victim_data,
                   "victim": cfg.victim.__dict__, "knockoff": cfg.knockoff.__dict__,
                   "data": cfg.data.__dict__},
        "device": str(device),
        "victim": {"accuracy": victim_acc, "history": hist_victim,
                   "params": models.count_params(victim)},
        "results": results,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    log("\n" + "=" * 76)
    log(" 最终结果")
    log("=" * 76)
    log(f" 目标模型 victim: " + "  ".join(f"{k} {v:.4f}" for k, v in victim_acc.items()))
    log(f" {'查询次数':>10}{'CIFAR':>10}{'CIFAR+MNIST':>14}{'MNIST':>10}{'fidelity':>10}")
    for r in results:
        log(f" {r['num_queries']:>10,}"
            f"{r['metrics']['CIFAR']['accuracy']:>10.4f}"
            f"{r['metrics']['CIFAR+MNIST']['accuracy']:>14.4f}"
            f"{r['metrics']['MNIST']['accuracy']:>10.4f}"
            f"{r['metrics']['CIFAR']['fidelity']:>10.4f}")
    log("=" * 76)
    log(f" 总耗时 {metrics['elapsed_sec']/60:.1f} 分钟")
    log("=" * 76)
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
