# -*- coding: utf-8 -*-
"""从 s14 表库做「自对弈采样可达局面」,并按 和棋/羊胜 均衡(狼胜在 s14 层趋近于 0)。

方法:从首着吃子后的 3 个局面出发
  C5->C3(和棋)、B5->B3(羊胜)、D5->D3(羊胜),
用表库的最优走法(胜方最快/负方最拖/和棋保和)+ 少量随机探索自对弈,
只走"留在 s14 层"的着法,收集可达局面并按 WDL 均衡。

用法: python rl/data_gen_reachable.py --target 100000 --out rl/data/sl_data.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ai import rules
from ai.rules import WOLF, SHEEP, popcount
from rl.features import encode, move_mask, move_to_idx, SYMS, transform_mask
from rl.tablebase import Tablebase
from rl.data_gen_tablebase import value_for, build_policy, legal_pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INIT_W = (1 << 1) | (1 << 2) | (1 << 3)
INIT_S = 33553408
STARTS = [
    (INIT_W ^ (1 << 2) | (1 << 12), INIT_S & ~(1 << 12), SHEEP),  # C5->C3 和棋
    (INIT_W ^ (1 << 1) | (1 << 11), INIT_S & ~(1 << 11), SHEEP),  # B5->B3 羊胜
    (INIT_W ^ (1 << 3) | (1 << 13), INIT_S & ~(1 << 13), SHEEP),  # D5->D3 羊胜
]


def non_capture_children(tb, wolves, sheep, turn):
    """留在 s14 层的走法 [(f,t,child_wdl,child_dtm)]。"""
    out = []
    for f, t in legal_pairs(wolves, sheep, turn):
        if turn == WOLF:
            cw, cs = rules.apply_wolf_move(wolves, sheep, f, t)
        else:
            cw, cs = rules.apply_sheep_move(wolves, sheep, f, t)
        if popcount(cs) != tb.sheep:
            continue  # 吃子 -> s13,本表不覆盖,跳过
        cwdl = tb.lookup_wdl(cw, cs, 1 - turn)
        cdtm = tb.lookup_dtm(cw, cs, 1 - turn)
        out.append((f, t, cwdl, cdtm if cdtm is not None else 0))
    return out


def optimal_noncapture(tb, wolves, sheep, turn, wdl):
    """当前局面"最优且留在 s14"的走法列表(同最优档)。"""
    ncm = non_capture_children(tb, wolves, sheep, turn)
    if not ncm:
        return []
    if wdl == 0:
        keep = [m for m in ncm if m[2] == 0]
        return keep if keep else ncm
    keep = [m for m in ncm if m[2] == wdl]  # 维持同一结果
    if not keep:
        return []
    winner = WOLF if wdl == 1 else SHEEP
    if turn == winner:
        best = min(m[3] for m in keep)
    else:
        best = max(m[3] for m in keep)
    return [m for m in keep if m[3] == best]


def generate(args):
    t0 = time.time()
    tb = Tablebase(14, args.dir)
    print(f"[reachable] 加载完成 {time.time() - t0:.1f}s", flush=True)
    rng = np.random.default_rng(args.seed)

    seen = set()
    buckets = {0: [], 1: [], 2: []}  # 0=和 1=狼胜 2=羊胜,存 (w,s,turn)
    games = 0
    max_games = args.max_games
    target = args.target

    while games < max_games:
        games += 1
        w, s, turn = STARTS[games % len(STARTS)]
        for _ in range(args.max_plies):
            key = (w, s, turn)
            if key not in seen:
                seen.add(key)
                wdl = tb.lookup_wdl(w, s, turn)
                buckets[wdl].append(key)
            wdl = tb.lookup_wdl(w, s, turn)
            ncm = non_capture_children(tb, w, s, turn)
            if not ncm:
                break  # 只能吃子离开 s14,或终局
            if rng.random() < args.epsilon:
                f, t = ncm[int(rng.integers(len(ncm)))][:2]
            else:
                opt = optimal_noncapture(tb, w, s, turn, wdl)
                if not opt:
                    break
                f, t = opt[int(rng.integers(len(opt)))][:2]
            if turn == WOLF:
                w, s = rules.apply_wolf_move(w, s, f, t)
            else:
                w, s = rules.apply_sheep_move(w, s, f, t)
            turn = 1 - turn
        # 提前满足:和/羊胜各 >= target
        if len(buckets[0]) >= target and len(buckets[2]) >= target:
            break
        if games % 200 == 0:
            print(f"[reachable] {games} 局  和={len(buckets[0])} 狼胜={len(buckets[1])} "
                  f"羊胜={len(buckets[2])}", flush=True)

    print(f"[reachable] 自对弈 {games} 局, 收集 和={len(buckets[0])} "
          f"狼胜={len(buckets[1])} 羊胜={len(buckets[2])}", flush=True)

    # 均衡采样:和棋与羊胜各取 n_bal(狼胜有多少算多少)
    n_bal = min(len(buckets[0]), len(buckets[2]))
    def pick(bucket, n):
        idx = rng.permutation(len(bucket))[:n]
        return [bucket[i] for i in idx]

    sel = pick(buckets[0], n_bal) + pick(buckets[2], n_bal) + pick(buckets[1], len(buckets[1]))
    rng.shuffle(sel)
    print(f"[reachable] 均衡: 和={n_bal} 羊胜={n_bal} 狼胜={len(buckets[1])}", flush=True)

    def build_sample(w, s, turn):
        legal = legal_pairs(w, s, turn)
        if not legal:
            return None
        pi = build_policy(tb, w, s, turn, legal)
        pi_vec = np.zeros(625, dtype=np.float16)
        for (f, t), p in zip(legal, pi):
            pi_vec[move_to_idx(f, t)] = p
        return (encode(w, s, turn, legal), pi_vec, move_mask(legal),
                value_for(tb.lookup_wdl(w, s, turn), turn))

    X, PI, MASK, V = [], [], [], []
    for w, s, turn in sel:
        for perm in (SYMS if args.augment else [np.arange(25)]):
            w2 = transform_mask(w, perm)
            s2 = transform_mask(s, perm)
            smp = build_sample(w2, s2, turn)
            if smp is not None:
                X.append(smp[0]); PI.append(smp[1]); MASK.append(smp[2]); V.append(smp[3])

    X = np.stack(X).astype(np.uint8)
    PI = np.stack(PI).astype(np.float16)
    MASK = np.stack(MASK).astype(np.uint8)
    V = np.asarray(V, dtype=np.float32)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, pi=PI, mask=MASK, v=V)
    print(f"[reachable] 完成 {len(V)} 样本 -> {args.out} (耗时 {time.time() - t0:.1f}s)", flush=True)
    nw = int((V == 1.0).sum()) + int((V == -1.0).sum())
    print(f"[reachable] 价值分布: 和={int((V == 0.0).sum())} "
          f"胜(+1)={int((V == 1.0).sum())} 负(-1)={int((V == -1.0).sum())}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "rl", "data", "lang-chi-yang-qi-tablebase-s14"))
    ap.add_argument("--target", type=int, default=100000)
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--max-plies", type=int, default=60)
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--augment", action="store_true", default=True, help="D4 对称增强 ×8")
    ap.add_argument("--out", default=os.path.join(ROOT, "rl", "data", "sl_data.npz"))
    ap.add_argument("--seed", type=int, default=0)
    generate(ap.parse_args())
