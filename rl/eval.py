# -*- coding: utf-8 -*-
"""评估:模型 vs 随机 / 模型 vs 模型 对弈。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from ai.protocol import GameState, Move, legal_moves, terminal_outcome
from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW
from rl.features import encode, move_mask, idx_to_move
from rl.model import PolicyValueNet, policy_probs, sample_action


def encode_state(state):
    legal = legal_moves(state)
    feats = encode(state.wolves, state.sheep, state.turn, [(m.frm, m.to) for m in legal])
    mask = move_mask([(m.frm, m.to) for m in legal])
    return feats, mask


def net_move_fn(net, device, temperature=1.0):
    """将模型适配为合法策略上的多项分布采样落子函数。"""
    def fn(state):
        feats, mask = encode_state(state)
        x = torch.from_numpy(feats).unsqueeze(0).float().to(device)
        m = torch.from_numpy(mask).unsqueeze(0).bool().to(device)
        with torch.no_grad():
            logits, _ = net(x)
        probs = policy_probs(logits, m, temperature)
        a = sample_action(probs).item()
        f, t = idx_to_move(a)
        cap = (state.turn == WOLF) and bool((state.sheep >> t) & 1)
        return Move(f, t, cap)
    return fn


def random_move_fn(state):
    import random
    return random.choice(legal_moves(state))


def play_match(model_move, opp_move, games, seed=0, trace_path=None):
    """model 在第 g 局交替执狼/执羊,统计 model 胜/负/和。"""
    import json
    import random
    records = []
    res = {"win": 0, "loss": 0, "draw": 0}
    for g in range(games):
        model_wolf = (g % 2 == 0)
        random.seed(seed + g)
        torch.manual_seed(seed + g)
        moves = []
        state = GameState()
        while True:
            over, outcome = terminal_outcome(state)
            if over:
                if outcome == DRAW:
                    res["draw"] += 1
                else:
                    model_win = (outcome == WOLF_WIN) == model_wolf
                    res["win" if model_win else "loss"] += 1
                records.append({'game': g+1, 'seed': seed+g, 'model_side': 'W' if model_wolf else 'S',
                                'result': outcome, 'ply': state.ply, 'moves': moves})
                break
            mv = model_move(state) if (state.turn == WOLF) == model_wolf else opp_move(state)
            if trace_path is not None:
                moves.append({'turn':state.turn, **mv.to_json()})
            state = state.after(mv)
    if trace_path is not None:
        from pathlib import Path
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    return res


def load_model(path, device="cpu", filters=64, layers=12):
    net = PolicyValueNet(in_channels=16, filters=filters, n_layers=layers).to(device)
    ck = torch.load(path, map_location=device)
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    return net


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="rl/checkpoints/sl_policy.pt")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_model(a.model, device, a.filters, a.layers)
    r = play_match(net_move_fn(net, device), random_move_fn, a.games, a.seed)
    n = a.games
    print(f"模型 vs 随机: 胜 {r['win']} 负 {r['loss']} 和 {r['draw']} "
          f"胜率 {r['win'] / n:.3f}")
