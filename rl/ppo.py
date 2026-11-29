# -*- coding: utf-8 -*-
"""阶段二:PPO 强化学习(自对弈)。

自对弈采集 -> GAE 优势 -> PPO 裁剪目标(策略+价值+熵) -> 周期评估 vs 随机。
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from ai.protocol import GameState, Move, legal_moves, terminal_outcome
from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW
from rl.common import Logger, seed_all
from rl.features import encode, move_mask, idx_to_move
from rl.model import PolicyValueNet, masked_probs, policy_probs, sample_action, count_params
from rl.mcts import value_for
from rl.eval import net_move_fn, random_move_fn, play_match


def play_episode(net, device):
    obs, masks, acts, logps, rews, vals = [], [], [], [], [], []
    state = GameState()
    while True:
        over, res = terminal_outcome(state)
        if over:
            return obs, masks, acts, logps, rews, vals, res
        legal = legal_moves(state)
        legal_pairs = [(m.frm, m.to) for m in legal]
        feats = encode(state.wolves, state.sheep, state.turn, legal_pairs)
        mask = move_mask(legal_pairs)
        x = torch.from_numpy(feats).unsqueeze(0).float().to(device)
        m = torch.from_numpy(mask).unsqueeze(0).bool().to(device)
        with torch.no_grad():
            logits, val = net(x)
        probs = policy_probs(logits, m)
        a = int(sample_action(probs).item())
        logp = float(torch.log(probs[0, a] + 1e-12).item())
        f, t = idx_to_move(a)
        cap = (state.turn == WOLF) and bool((state.sheep >> t) & 1)
        ns = state.after(Move(f, t, cap))
        over2, res2 = terminal_outcome(ns)
        r = value_for(state.turn, res2) if over2 else 0.0
        obs.append(feats); masks.append(mask); acts.append(a); logps.append(logp)
        vals.append(float(val.item())); rews.append(r)
        state = ns


def gae(rews, vals, gamma, lam):
    rews = np.asarray(rews, dtype=np.float32)
    vals = np.asarray(vals, dtype=np.float32)
    T = len(rews)
    advs = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    next_val = 0.0
    for t in range(T - 1, -1, -1):
        delta = rews[t] + gamma * next_val - vals[t]
        last_gae = delta + gamma * lam * last_gae
        advs[t] = last_gae
        next_val = vals[t]
    return advs, advs + vals


def collect(net, device, n_steps, gamma, lam):
    obs, masks, acts, logps, rews, vals = [], [], [], [], [], []
    advs, rets, results = [], [], []
    total = 0
    while total < n_steps:
        o, m, a, lp, rw, v, res = play_episode(net, device)
        adv, ret = gae(rw, v, gamma, lam)
        obs.extend(o); masks.extend(m); acts.extend(a); logps.extend(lp)
        rews.extend(rw); vals.extend(v); advs.extend(adv); rets.extend(ret)
        results.append(res)
        total += len(a)
    return (np.stack(obs).astype(np.float32),
            np.stack(masks).astype(np.uint8),
            np.asarray(acts, dtype=np.int64),
            np.asarray(logps, dtype=np.float32),
            np.asarray(vals, dtype=np.float32),
            np.asarray(advs, dtype=np.float32),
            np.asarray(rets, dtype=np.float32),
            results)


def ppo_update(net, opt, obs, masks, acts, old_logp, advs, rets,
               eps, c1, c2, epochs, minibatch, device, ref_net=None, kl_coef=0.0):
    N = obs.shape[0]
    obs_t = torch.from_numpy(obs).to(device)
    masks_t = torch.from_numpy(masks).bool().to(device)
    acts_t = torch.from_numpy(acts).to(device)
    old_logp_t = torch.from_numpy(old_logp).to(device)
    advs_t = torch.from_numpy(advs).to(device)
    rets_t = torch.from_numpy(rets).to(device)
    advs_t = (advs_t - advs_t.mean()) / (advs_t.std() + 1e-8)

    agg = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
           "loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0, "kl_to_ref": 0.0}
    n_batch = 0
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, minibatch):
            idx = perm[i:i + minibatch]
            logits, val = net(obs_t[idx])
            probs = masked_probs(logits, masks_t[idx])
            logp = torch.log(probs.gather(1, acts_t[idx].unsqueeze(1)) + 1e-12).squeeze(1)
            ratio = torch.exp(logp - old_logp_t[idx])
            adv = advs_t[idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - eps, 1 + eps) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((val - rets_t[idx]) ** 2).mean()
            ent = -(probs * torch.log(probs + 1e-12)).sum(1).mean()
            loss = policy_loss + c2 * value_loss - c1 * ent
            if ref_net is not None and kl_coef > 0:
                with torch.no_grad():
                    r_logits, _ = ref_net(obs_t[idx])
                    r_probs = masked_probs(r_logits, masks_t[idx])
                    r_logp = torch.log(r_probs.gather(1, acts_t[idx].unsqueeze(1)) + 1e-12).squeeze(1)
                kl_pen = (logp - r_logp).mean()
                loss = loss + kl_coef * kl_pen
                agg["kl_to_ref"] += kl_pen.item()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                agg["approx_kl"] += ((ratio - 1) - (logp - old_logp_t[idx])).mean().item()
                agg["clip_frac"] += ((ratio - 1).abs() > eps).float().mean().item()
            agg["policy_loss"] += policy_loss.item()
            agg["value_loss"] += value_loss.item()
            agg["entropy"] += ent.item()
            agg["loss"] += loss.item()
            n_batch += 1
    return {k: v / max(1, n_batch) for k, v in agg.items()}


def train(args):
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PPO] device={device}")

    net = PolicyValueNet(16, args.filters, args.layers).to(device)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=device)
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        print(f"[PPO] 从 {args.init} 初始化")
    print(f"[PPO] 参数量={count_params(net)}")

    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "ppo_run"), use_tensorboard=not args.no_tb)
    best_path = os.path.join(args.out_dir, "best.pt")
    best_wr = -1.0

    for it in range(args.iters):
        t0 = time.time()
        (obs, masks, acts, old_logp, vals, advs, rets, results) = \
            collect(net, device, args.steps, args.gamma, args.lam)
        metrics = ppo_update(net, opt, obs, masks, acts, old_logp, advs, rets,
                             args.eps, args.c1, args.c2, args.epochs, args.minibatch, device)
        step = (it + 1) * args.steps
        wolf_wr = sum(1 for r in results if r == WOLF_WIN) / len(results)
        logger.log(step, mean_value=float(vals.mean()), mean_reward=float(vals.mean() * 0),
                   selfplay_wolf_winrate=wolf_wr, episodes=len(results), **metrics)
        print(f"[PPO] iter {it + 1}/{args.iters} steps={step} "
              f"ploss={metrics['policy_loss']:.4f} vloss={metrics['value_loss']:.4f} "
              f"ent={metrics['entropy']:.4f} kl={metrics['approx_kl']:.4f} "
              f"wolf_wr={wolf_wr:.2f} ({time.time() - t0:.1f}s)", flush=True)

        if (it + 1) % args.eval_every == 0:
            r = play_match(net_move_fn(net, device), random_move_fn, args.eval_games, args.seed + it)
            wr = r["win"] / args.eval_games
            logger.log(step, eval_win=r["win"], eval_loss=r["loss"], eval_draw=r["draw"],
                       eval_winrate=wr)
            print(f"[PPO] eval vs 随机: 胜{r['win']} 负{r['loss']} 和{r['draw']} 胜率{wr:.3f}")
            if wr > best_wr:
                best_wr = wr
                torch.save({"state_dict": net.state_dict(), "args": vars(args)}, best_path)
                print(f"[PPO] 新最佳 -> {best_path} (胜率 {wr:.3f})")

    torch.save({"state_dict": net.state_dict(), "args": vars(args)},
               os.path.join(args.out_dir, "final.pt"))
    print(f"[PPO] 完成, 最佳胜率 {best_wr:.3f}")
    logger.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="rl/checkpoints/sl_policy.pt")
    ap.add_argument("--out-dir", default="rl/checkpoints")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--c1", type=float, default=0.01)
    ap.add_argument("--c2", type=float, default=0.5)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tb", action="store_true")
    train(ap.parse_args())
