# -*- coding: utf-8 -*-
"""SL 数据生成:MCTS 专家自对弈 -> 结构化样本(npz)。

每个样本:{X:(16,5,5), pi:(625,), mask:(625,), v:标量}。
支持 D4 对称增强(×8)。
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ai.protocol import GameState, legal_moves, terminal_outcome
from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW
from rl.features import (encode, move_mask, move_to_idx, idx_to_move,
                         SYMS, transform_mask)
from rl.mcts import mcts_policy, value_for


def _sample_move(dist, temperature=1.0):
    ks = list(dist.keys())
    ps = np.array([dist[k] for k in ks], dtype=np.float64)
    if temperature != 1.0:
        ps = ps ** (1.0 / temperature)
    ps /= ps.sum()
    return int(ks[np.random.choice(len(ks), p=ps)])


def play_game(n_sim: int, temperature: float = 1.0):
    """返回 [(GameState, dist{action_idx:prob})] 直到终局,以及终局结果。"""
    state = GameState()
    records = []
    while True:
        over, res = terminal_outcome(state)
        if over:
            return records, res
        dist = mcts_policy(state, n_sim=n_sim)
        a = _sample_move(dist, temperature)
        f, t = idx_to_move(a)
        records.append((state, dist))
        state = state.after(legal_move_obj(state, f, t))
    return records, None  # unreachable


def legal_move_obj(state, f, t):
    from ai.protocol import Move
    cap = (state.turn == WOLF) and bool((state.sheep >> t) & 1)
    return Move(f, t, cap)


def _to_samples(records, res):
    samples = []
    for state, dist in records:
        legal = [(m.frm, m.to) for m in legal_moves(state)]
        v = value_for(state.turn, res)
        samples.append((state.wolves, state.sheep, state.turn, dist, v, legal))
    return samples


def _augment(wolves, sheep, turn, dist, v, legal):
    """D4 对称 ×8。返回 [(w,s,turn,dist,v,legal)]。"""
    out = []
    for perm in SYMS:
        w2 = transform_mask(wolves, perm)
        s2 = transform_mask(sheep, perm)
        dist2 = {}
        for a, pr in dist.items():
            f, t = idx_to_move(a)
            dist2[move_to_idx(int(perm[f]), int(perm[t]))] = pr
        legal2 = [(int(perm[f]), int(perm[t])) for f, t in legal]
        out.append((w2, s2, turn, dist2, v, legal2))
    return out


def generate(args):
    t0 = time.time()
    X, PI, MASK, V = [], [], [], []
    for g in range(args.games):
        records, res = play_game(args.sims, args.temperature)
        for (w, s, turn, dist, v, legal) in _to_samples(records, res):
            if args.augment:
                variants = _augment(w, s, turn, dist, v, legal)
            else:
                variants = [(w, s, turn, dist, v, legal)]
            for (w2, s2, t2, dist2, v2, legal2) in variants:
                X.append(encode(w2, s2, t2, legal2))
                pi = np.zeros(625, dtype=np.float16)
                for a, pr in dist2.items():
                    pi[a] = pr
                PI.append(pi)
                MASK.append(move_mask(legal2))
                V.append(v2)
        if (g + 1) % max(1, args.games // 10) == 0:
            print(f"[data_gen] {g + 1}/{args.games} 局, 累计样本 {len(V)}",
                  flush=True)

    X = np.stack(X).astype(np.uint8)
    PI = np.stack(PI).astype(np.float16)
    MASK = np.stack(MASK).astype(np.uint8)
    V = np.asarray(V, dtype=np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "sl_data.npz")
    np.savez_compressed(path, X=X, pi=PI, mask=MASK, v=V)
    print(f"[data_gen] 完成: {len(V)} 样本 -> {path} (耗时 {time.time() - t0:.1f}s)")
    print(f"[data_gen] X{X.shape} pi{PI.shape} mask{MASK.shape} v{V.shape}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--out-dir", default="rl/data")
    generate(ap.parse_args())
