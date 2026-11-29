# -*- coding: utf-8 -*-
"""强化学习自对弈训练(不新增数据,把现有模型往极限推)。

- 自对弈采集(当前策略 vs 当前策略,标准 PPO);
- 每 N 轮评估: vs 随机、vs 固定 SL 基线、vs 冠军快照(头对头);
- 冠军快照晋升:当前模型头对头胜率 > 阈值时,把冠军更新为当前模型;
- 综合分(vs 随机 + vs 基线)更高才存档 best,天然防退化;
- 全程写 TensorBoard(metrics.jsonl + tb)。

用法: python rl/selfplay_train.py --init rl/checkpoints/best.pt --iters 400
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW
from rl.common import Logger, seed_all
from rl.model import PolicyValueNet, count_params
from rl.ppo import collect, ppo_update
from rl.eval import net_move_fn, random_move_fn, play_match, load_model


def train(args):
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SP] device={device}")

    net = PolicyValueNet(16, args.filters, args.layers).to(device)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=device)
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        print(f"[SP] 从 {args.init} 初始化")
    print(f"[SP] 参数量={count_params(net)}")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "selfplay_run"), use_tensorboard=not args.no_tb)

    # 固定基线(SL 模型) + 冠军快照
    baseline = None
    if args.baseline and os.path.exists(args.baseline):
        baseline = load_model(args.baseline, device, args.filters, args.layers)
        print(f"[SP] 固定基线: {args.baseline}")
    champion = copy.deepcopy(net)
    champion.eval()

    best_path = os.path.join(args.out_dir, "best.pt")
    best_score = -1e9

    for it in range(args.iters):
        t0 = time.time()
        (obs, masks, acts, old_logp, vals, advs, rets, results) = \
            collect(net, device, args.steps, args.gamma, args.lam)
        metrics = ppo_update(net, opt, obs, masks, acts, old_logp, advs, rets,
                             args.eps, args.c1, args.c2, args.epochs, args.minibatch, device,
                             ref_net=baseline, kl_coef=args.kl_coef)
        step = (it + 1) * args.steps
        wolf_wr = sum(1 for r in results if r == WOLF_WIN) / max(1, len(results))
        logger.log(step, mean_value=float(vals.mean()),
                   selfplay_wolf_winrate=wolf_wr, episodes=len(results), **metrics)
        print(f"[SP] iter {it + 1}/{args.iters} steps={step} "
              f"ploss={metrics['policy_loss']:.4f} vloss={metrics['value_loss']:.4f} "
              f"ent={metrics['entropy']:.4f} kl={metrics['approx_kl']:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)

        if (it + 1) % args.eval_every == 0:
            mv = net_move_fn(net, device)
            r_rand = play_match(mv, random_move_fn, args.eval_games, args.seed + it)
            wr_rand = r_rand["win"] / args.eval_games
            wr_base = 0.0
            if baseline is not None:
                rb = play_match(mv, net_move_fn(baseline, device), args.eval_games, args.seed + it)
                wr_base = rb["win"] / args.eval_games
            rc = play_match(mv, net_move_fn(champion, device), args.eval_games, args.seed + it)
            wr_champ = rc["win"] / args.eval_games
            logger.log(step, eval_winrate_random=wr_rand,
                       eval_winrate_baseline=wr_base, eval_winrate_champion=wr_champ)
            print(f"[SP] eval 随机={wr_rand:.3f} 固定基线={wr_base:.3f} 冠军={wr_champ:.3f}",
                  flush=True)

            score = wr_rand + wr_base
            if score > best_score:
                best_score = score
                torch.save({"state_dict": net.state_dict(), "args": vars(args)}, best_path)
                print(f"[SP] 新最佳 score={score:.3f} -> {best_path}", flush=True)
            if wr_champ > args.promote_threshold:
                champion = copy.deepcopy(net)
                champion.eval()
                print(f"[SP] 冠军更新 (头对头 {wr_champ:.3f})", flush=True)

    torch.save({"state_dict": net.state_dict(), "args": vars(args)},
               os.path.join(args.out_dir, "final.pt"))
    if best_score == -1e9:
        print("[SP] 完成，阶段内未评估；已保存最终模型，等待后续新旧模型对战")
    else:
        print(f"[SP] 完成, 最佳综合分 {best_score:.3f}")
    logger.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="rl/checkpoints/best.pt")
    ap.add_argument("--baseline", default="rl/checkpoints/sl_policy.pt")
    ap.add_argument("--out-dir", default="rl/checkpoints")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--c1", type=float, default=0.01)
    ap.add_argument("--c2", type=float, default=0.5)
    ap.add_argument("--kl-coef", type=float, default=0.1, help="对 SL 基线的 KL 正则(防坍缩)")
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=60)
    ap.add_argument("--promote-threshold", type=float, default=0.52)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tb", action="store_true")
    train(ap.parse_args())
