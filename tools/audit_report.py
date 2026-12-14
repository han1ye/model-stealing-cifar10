"""核对报告里的数字是否都来自真实运行（两组实验）"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
REPORT = os.path.join(PROJ, "reports", "实验报告.md")

# 这些数字来自「替代模型只训 12 轮」的那次运行（同一个 victim），
# 之后被 25 轮的结果覆盖，所以不在当前 metrics.json 里，但确实是实测值。
ABLATION = {0.6925, 0.6966}

real = set()


def add(v):
    try:
        real.add(round(float(v), 4))
    except (TypeError, ValueError):
        pass


def walk(o):
    if isinstance(o, dict):
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
    else:
        add(o)


for sub in ("outputs", "outputs_merged"):
    path = os.path.join(PROJ, sub, "metrics.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            walk(json.load(fh))
        print(f"已载入 {sub}/metrics.json")

text = open(REPORT, encoding="utf-8").read()
nums = sorted({round(float(n), 4) for n in re.findall(r"\b\d+\.\d{4}\b", text)})
bad = [n for n in nums if n not in real and n not in ABLATION]

print(f"\n报告中 4 位小数数值: {len(nums)} 个")
print(f"能对上: {len(nums) - len(bad)} 个（含 {len(ABLATION & set(nums))} 个来自 12 轮消融那次运行）")
print(f"对不上: {len(bad)} 个")
for b in bad:
    line = next((ln.strip() for ln in text.splitlines() if f"{b:.4f}" in ln), "")
    print(f"  [可疑] {b:.4f}  <- {line[:80]}")

# 关键指标逐条核对
print("\n关键数字核对：")
for sub, label in (("outputs", "主实验"), ("outputs_merged", "对照")):
    p = os.path.join(PROJ, sub, "metrics.json")
    if not os.path.isfile(p):
        continue
    m = json.load(open(p, encoding="utf-8"))
    last = m["results"][-1]["metrics"]
    checks = {
        f"{label} victim CIFAR": m["victim"]["accuracy"]["CIFAR"],
        f"{label} 50k CIFAR acc": last["CIFAR"]["accuracy"],
        f"{label} 50k CIFAR fid": last["CIFAR"]["fidelity"],
        f"{label} 50k MNIST acc": last["MNIST"]["accuracy"],
    }
    for k, v in checks.items():
        print(f"  {k:26s} = {v:.4f}   文中出现: {f'{v:.4f}' in text}")

sys.exit(0 if not bad else 2)
