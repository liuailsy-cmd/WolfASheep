# -*- coding: utf-8 -*-
"""在线学习训练:人机对局信号 + 带扰动的自对弈 -> SL 微调。

数据来源(按优先级):
  1) 人机对局(前端上报到 rl/data/human_games.jsonl),目标走法=对局中实际走的那步;
  2) 自对弈兜底(无人类数据时):
     - vs 随机算法;
     - vs 最强模型(自对弈);
     均加"随机干扰项"(温度采样 + ε-贪心随机走),目标走法=模型当前的最优(argmax)走法。

训练方式:SL 微调(交叉熵 + 价值 MSE),从当前最佳模型热启动,小学习率防遗忘。

用法: python rl/online_train.py --selfplay-games 100 --epochs 5
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from ai import rules
from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW
from ai.protocol import GameState, Move, legal_moves, terminal_outcome
from rl.features import encode, move_mask, move_to_idx, idx_to_move
from rl.model import PolicyValueNet, masked_probs, sample_action, greedy_action
from rl.eval import load_model
from rl.data_gen_tablebase import legal_pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------- 数据读取 ----------
def read_human_games(path: str):
    games = []
    if not os.path.exists(path):
        return games
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                games.append(json.loads(line))
    return games


# ---------- 自对弈(带扰动) ----------
def model_moves(net, device, state, temperature, epsilon, rng):
    """返回 (greedy_action_idx, sampled_action_idx, legal_moves_list)。"""
    legal = legal_moves(state)
    pairs = [(m.frm, m.to) for m in legal]
    feats = encode(state.wolves, state.sheep, state.turn, pairs)
    mask = move_mask(pairs)
    x = torch.from_numpy(feats).unsqueeze(0).float().to(device)
    m = torch.from_numpy(mask).unsqueeze(0).bool().to(device)
    with torch.no_grad():
        logits, _ = net(x)
    greedy_a = int(greedy_action(logits, m).item())
    if rng.random() < epsilon:
        sampled_a = move_to_idx(*pairs[rng.randrange(len(pairs))])
    else:
        probs = masked_probs(logits, m) ** (1.0 / max(1e-6, temperature))
        probs /= probs.sum(1, keepdim=True)
        sampled_a = int(sample_action(probs).item())
    return greedy_a, sampled_a, legal


def play_game_record(net, device, temperature, epsilon, rng, mode, model_wolf):
    """打一局并记录。mode='random' 时 model_wolf 决定模型执狼还是执羊;mode='self' 双方都是模型。"""
    state = GameState()
    moves = []
    while True:
        over, res = terminal_outcome(state)
        if over:
            return {"moves": moves, "result": res}
        greedy_a, sampled_a, legal = model_moves(net, device, state, temperature, epsilon, rng)
        pairs = [(m.frm, m.to) for m in legal]
        if mode == "random":
            is_model = (state.turn == WOLF) == model_wolf
            played_a = sampled_a if is_model else move_to_idx(*pairs[rng.randrange(len(pairs))])
        else:  # self-play
            played_a = sampled_a
        gf, gt = idx_to_move(greedy_a)
        moves.append({"wolves": state.wolves, "sheep": state.sheep, "turn": state.turn,
                      "from": gf, "to": gt})
        pf, pt = idx_to_move(played_a)
        cap = (state.turn == WOLF) and bool((state.sheep >> pt) & 1)
        state = state.after(Move(pf, pt, cap))


def generate_selfplay(net, device, n_games, temperature, epsilon, seed):
    rng = random.Random(seed)
    games = []
    for i in range(n_games):
        mode = "random" if (i % 3 != 0) else "self"  # 1/3 自对弈, 2/3 vs 随机
        model_wolf = (i % 2 == 0)
        games.append(play_game_record(net, device, temperature, epsilon, rng, mode, model_wolf))
    return games


# ---------- 对局 -> 样本 ----------
def value_for_result(turn: int, result: int) -> float:
    if result == DRAW:
        return 0.0
    winner = WOLF if result == WOLF_WIN else SHEEP
    return 1.0 if winner == turn else -1.0


def games_to_samples(games):
    X, PI, MASK, V = [], [], [], []
    for game in games:
        result = game["result"]
        for m in game.get("moves", []):
            w, s, t = m["wolves"], m["sheep"], m["turn"]
            legal = legal_pairs(w, s, t)
            if not legal:
                continue
            piv = np.zeros(625, dtype=np.float16)
            piv[move_to_idx(m["from"], m["to"])] = 1.0  # one-hot 目标走法
            X.append(encode(w, s, t, legal))
            PI.append(piv)
            MASK.append(move_mask(legal))
            V.append(value_for_result(t, result))
    return (np.stack(X).astype(np.uint8),
            np.stack(PI).astype(np.float16),
            np.stack(MASK).astype(np.uint8),
            np.asarray(V, dtype=np.float32))


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(args.init, device, args.filters, args.layers)

    human = read_human_games(args.human_games)
    print(f"[online] 人类对局: {len(human)} 局", flush=True)
    sp = generate_selfplay(net, device, args.selfplay_games, args.temperature, args.epsilon, args.seed)
    print(f"[online] 自对弈(扰动): {len(sp)} 局", flush=True)

    games = human + sp
    if not games:
        print("[online] 无对局数据,跳过训练")
        return

    X, PI, MASK, V = games_to_samples(games)
    print(f"[online] 共 {len(V)} 样本(人类 {sum(1 for g in human for _ in g.get('moves', []))} + "
          f"自对弈 {len(V) - sum(1 for g in human for _ in g.get('moves', []))})", flush=True)
    os.makedirs(os.path.dirname(args.out_data) or ".", exist_ok=True)
    np.savez_compressed(args.out_data, X=X, pi=PI, mask=MASK, v=V)

    # SL 微调(从当前最佳模型热启动,小学习率)
    from rl.sl_train import train as sl_train
    sl_train(argparse.Namespace(
        data=args.out_data, out_dir=args.out_dir, epochs=args.epochs, batch=args.batch,
        lr=args.lr, wd=1e-4, lambda_v=0.1, filters=args.filters, layers=args.layers,
        val_frac=0.1, init=args.init, seed=args.seed, no_tb=args.no_tb))

    # 导出为部署模型(前端 model.pt)
    sl_ckpt = os.path.join(args.out_dir, "sl_policy.pt")
    model_ckpt = os.path.join(args.out_dir, "model.pt")
    from rl.export import export
    export(sl_ckpt, model_ckpt, args.filters, args.layers)
    print(f"[online] 已更新部署模型 {model_ckpt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(ROOT, "rl", "checkpoints", "model.pt"))
    ap.add_argument("--human-games", default=os.path.join(ROOT, "rl", "data", "human_games.jsonl"))
    ap.add_argument("--out-data", default=os.path.join(ROOT, "rl", "data", "online_data.npz"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "rl", "checkpoints"))
    ap.add_argument("--selfplay-games", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=1.0, help="温度采样(越大越随机)")
    ap.add_argument("--epsilon", type=float, default=0.1, help="ε-贪心随机走概率")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tb", action="store_true")
    train(ap.parse_args())
