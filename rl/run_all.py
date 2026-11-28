# -*- coding: utf-8 -*-
"""一键训练编排:数据生成 -> SL -> PPO -> 导出 -> 评估。

用法(在 wolf-sheep 目录下):
  python rl/run_all.py                 # 完整训练(默认)
  python rl/run_all.py --smoke         # 极简冒烟,快速验证全流程
  python rl/run_all.py --games 150 --sims 25 --ppo-iters 40   # 更强/更慢
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rl import data_gen, sl_train
from rl import ppo as ppo_mod
from rl import export as export_mod


def _ns(**kw):
    return argparse.Namespace(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="极简参数快速冒烟")
    ap.add_argument("--games", type=int, default=80, help="MCTS 专家自对弈局数")
    ap.add_argument("--sims", type=int, default=15, help="每步 MCTS 模拟数")
    ap.add_argument("--augment", action="store_true", default=True, help="D4 对称增强 ×8")
    ap.add_argument("--sl-epochs", type=int, default=12)
    ap.add_argument("--sl-batch", type=int, default=512)
    ap.add_argument("--ppo-iters", type=int, default=20)
    ap.add_argument("--ppo-steps", type=int, default=1024)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--eval-games", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "rl", "data"))
    ap.add_argument("--ckpt-dir", default=os.path.join(ROOT, "rl", "checkpoints"))
    ap.add_argument("--force", action="store_true", help="重新生成数据")
    ap.add_argument("--no-tb", action="store_true", help="关闭 TensorBoard")
    a = ap.parse_args()

    if a.smoke:
        a.games, a.sims, a.augment = 3, 10, False
        a.sl_epochs, a.sl_batch = 2, 64
        a.ppo_iters, a.ppo_steps = 1, 64
        a.eval_games = 10

    t_all = time.time()
    data_path = os.path.join(a.data_dir, "sl_data.npz")
    sl_ckpt = os.path.join(a.ckpt_dir, "sl_policy.pt")
    best_ckpt = os.path.join(a.ckpt_dir, "best.pt")
    final_ckpt = os.path.join(a.ckpt_dir, "final.pt")
    model_ckpt = os.path.join(a.ckpt_dir, "model.pt")
    os.makedirs(a.data_dir, exist_ok=True)
    os.makedirs(a.ckpt_dir, exist_ok=True)

    # 1) 数据生成
    if a.force or not os.path.exists(data_path):
        print(f"\n========== [1/5] 生成 SL 数据 (games={a.games}, sims={a.sims}, "
              f"augment={a.augment}) ==========", flush=True)
        data_gen.generate(_ns(games=a.games, sims=a.sims, temperature=1.0,
                              augment=a.augment, out_dir=a.data_dir))
    else:
        print(f"\n[1/5] 已存在 {data_path}, 跳过生成(用 --force 重新生成)", flush=True)

    # 2) SL 训练
    print(f"\n========== [2/5] 监督学习 (epochs={a.sl_epochs}) ==========", flush=True)
    sl_train.train(_ns(data=data_path, out_dir=a.ckpt_dir, epochs=a.sl_epochs,
                       batch=a.sl_batch, lr=1e-3, wd=1e-4, lambda_v=0.1,
                       filters=a.filters, layers=a.layers, val_frac=0.1,
                       seed=a.seed, no_tb=a.no_tb, init=None))

    # 3) PPO 强化学习
    print(f"\n========== [3/5] PPO 自对弈 (iters={a.ppo_iters}) ==========", flush=True)
    ppo_mod.train(_ns(init=sl_ckpt, out_dir=a.ckpt_dir, iters=a.ppo_iters,
                      steps=a.ppo_steps, minibatch=256, epochs=4, lr=1e-4,
                      gamma=0.99, lam=0.95, eps=0.2, c1=0.01, c2=0.5,
                      filters=a.filters, layers=a.layers, eval_every=4,
                      eval_games=a.eval_games, seed=a.seed, no_tb=a.no_tb))

    # 4) 导出(best -> final -> sl 兜底)
    src = best_ckpt if os.path.exists(best_ckpt) else \
          (final_ckpt if os.path.exists(final_ckpt) else sl_ckpt)
    print(f"\n========== [4/5] 导出部署检查点 ({src}) ==========", flush=True)
    export_mod.export(src, model_ckpt, a.filters, a.layers)

    # 5) 评估 vs 随机
    print("\n========== [5/5] 评估(模型 vs 随机) ==========", flush=True)
    import torch
    from rl.eval import load_model, net_move_fn, random_move_fn, play_match
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(model_ckpt, device, a.filters, a.layers)
    r = play_match(net_move_fn(net, device), random_move_fn, a.eval_games, a.seed)
    n = a.eval_games
    print(f"模型 vs 随机: 胜 {r['win']} 负 {r['loss']} 和 {r['draw']} "
          f"胜率 {r['win'] / n:.3f}")

    print(f"\n全部完成, 总耗时 {time.time() - t_all:.1f}s")
    print(f"部署模型: {model_ckpt}")


if __name__ == "__main__":
    main()
