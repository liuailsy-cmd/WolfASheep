# -*- coding: utf-8 -*-
"""训练看板:读取 metrics.jsonl,生成 matplotlib 汇总图 PNG。"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CKPT = os.path.join(ROOT, "rl", "checkpoints")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def series(rows, key):
    xs, ys = [], []
    for r in rows:
        if key in r and r.get(key) is not None:
            xs.append(r.get("step", r.get("epoch", len(xs))))
            ys.append(r[key])
    return xs, ys


def plot(out_path=None):
    sl = read_jsonl(os.path.join(CKPT, "sl_run", "metrics.jsonl"))
    ppo = read_jsonl(os.path.join(CKPT, "ppo_run", "metrics.jsonl"))

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle("狼吃羊棋 · AlphaGo 式强化学习训练看板", fontsize=15, fontweight="bold")

    # ---- SL ----
    ax = axes[0, 0]
    for k in ("loss_pi", "loss_v", "loss"):
        x, y = series(sl, k)
        ax.plot(x, y, label=k, linewidth=1)
    ax.set_title("SL 损失"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    x1, y1 = series(sl, "val_top1")
    x3, y3 = series(sl, "val_top3")
    ax.plot(x1, y1, "o-", label="top-1 acc")
    ax.plot(x3, y3, "o-", label="top-3 acc")
    ax.set_title("SL 策略命中率(验证集)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_ylim(0, 1)

    ax = axes[0, 2]
    x, y = series(sl, "val_mae")
    ax.plot(x, y, "o-", color="tab:red", label="value MAE")
    ax.set_title("SL 价值误差(验证集)"); ax.legend(); ax.grid(alpha=0.3)

    # ---- PPO ----
    ax = axes[1, 0]
    for k in ("policy_loss", "value_loss"):
        x, y = series(ppo, k)
        ax.plot(x, y, label=k, linewidth=1.2)
    ax.set_title("PPO 损失"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    x, y = series(ppo, "entropy")
    ax.plot(x, y, label="entropy", color="tab:green", linewidth=1.2)
    ax2 = ax.twinx()
    x, y = series(ppo, "approx_kl")
    ax2.plot(x, y, label="approx_kl", color="tab:orange", linewidth=1.2)
    ax.set_title("PPO 熵 / KL"); ax.grid(alpha=0.3)
    ax.legend(loc="upper left"); ax2.legend(loc="upper right")

    ax = axes[1, 2]
    x, y = series(ppo, "selfplay_wolf_winrate")
    ax.plot(x, y, "o-", label="自对弈狼胜率", color="tab:purple")
    x, y = series(ppo, "eval_winrate")
    if x:
        ax.plot(x, y, "s-", label="评估胜率(vs 随机)", color="tab:red", markersize=7)
    ax.set_title("PPO 胜率"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = out_path or os.path.join(CKPT, "training_dashboard.png")
    fig.savefig(out, dpi=115, bbox_inches="tight")
    print(f"[plot] 已保存 {out}")
    print(f"[plot] SL 日志 {len(sl)} 条, PPO 日志 {len(ppo)} 条")


if __name__ == "__main__":
    plot()
