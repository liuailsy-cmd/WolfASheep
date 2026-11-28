# -*- coding: utf-8 -*-
"""从强解表库(.wdlz/.dtmz)生成 SL 训练数据(结构化 npz)。

每个样本 = 一个 14 羊局面:
  X    (16,5,5)  特征
  pi   (625,)    目标策略(最优走法 softmax,用 DTM 细化快杀/顽抗)
  mask (625,)    合法掩码
  v    (,)       目标价值(当前行棋方视角 +1胜/-1负/0和)

用法: python rl/data_gen_tablebase.py --samples 300000 --out rl/data/sl_data.npz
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
from rl.features import encode, move_mask, move_to_idx
from rl.tablebase import Tablebase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def value_for(wdl: int, turn: int) -> float:
    """表库 WDL(0和/1狼胜/2羊胜) -> 当前行棋方视角值。"""
    if wdl == 0:
        return 0.0
    winner = WOLF if wdl == 1 else SHEEP
    return 1.0 if winner == turn else -1.0


def child_score(child_wdl: int, turn: int) -> float:
    """走子后的分数(当前行棋方视角),用于策略 softmax。纯 WDL,不依赖 DTM。"""
    if child_wdl == 0:
        return 0.0  # 和
    winner = WOLF if child_wdl == 1 else SHEEP
    return 2.0 if winner == turn else -2.0


def wolf_mobility(wolves, sheep):
    """狼的合法走法数(含吃子),羊方进攻目标=压缩它。"""
    return len(rules.wolf_moves(wolves, sheep))


def legal_pairs(wolves, sheep, turn):
    if turn == WOLF:
        return [(f, t) for f, t, _ in rules.wolf_moves(wolves, sheep)]
    return [(f, t) for f, t, _ in rules.sheep_moves(wolves, sheep)]


def build_policy(tb: Tablebase, wolves, sheep, turn, legal):
    """返回 625 维策略概率分布(纯 WDL + 进攻性启发)。

    进攻性启发:
      - 狼吃子(少一层):按当前结果给"推进"高分(狼胜>和棋>羊胜),鼓励主动吃子;
      - 羊方:胜着中奖励"压缩狼机动性"(围狼)。
    """
    cur_wdl = tb.lookup_wdl(wolves, sheep, turn)
    scores = np.empty(len(legal), dtype=np.float64)
    for i, (f, t) in enumerate(legal):
        if turn == WOLF:
            cw, cs = rules.apply_wolf_move(wolves, sheep, f, t)
        else:
            cw, cs = rules.apply_sheep_move(wolves, sheep, f, t)
        capture = (popcount(cs) != tb.sheep)  # 狼吃子 -> 少一层
        if not capture:
            cwdl = tb.lookup_wdl(cw, cs, 1 - turn)
            s = child_score(cwdl, turn)
            if turn == SHEEP and cwdl != 0:
                winner = WOLF if cwdl == 1 else SHEEP
                if winner == SHEEP:  # 羊胜着:奖励围狼(压缩狼机动性)
                    s += 0.08 * (wolf_mobility(wolves, sheep) - wolf_mobility(cw, cs))
        else:
            if cur_wdl == 1:      # 当前狼胜:吃子=推进进攻
                s = 2.4
            elif cur_wdl == 0:    # 当前和棋:吃子=施压
                s = 1.2
            else:                 # 当前羊胜(狼负):吃子可能"毒吃",保守
                s = 0.4
        scores[i] = s
    scores -= scores.max()
    probs = np.exp(scores)
    probs /= probs.sum()
    return probs


def generate(args):
    t0 = time.time()
    tb = Tablebase(14, args.dir)
    print(f"[tablebase] states={tb.states} or_count={tb.or_count} dtm_bits={tb.dtm_bits} "
          f"(加载 {time.time() - t0:.1f}s)", flush=True)

    rng = np.random.default_rng(args.seed)
    X, PI, MASK, V = [], [], [], []
    counts = {0: 0, 1: 0, 2: 0}
    n = 0
    report_every = max(1, args.samples // 20)
    t_last = time.time()
    while n < args.samples:
        wr = int(rng.integers(0, 2300))
        sr = int(rng.integers(0, tb.C22s))
        turn = int(rng.integers(0, 2))
        wolves, sheep, _ = tb.decode(wr, sr, turn)
        wdl = tb.lookup_wdl(wolves, sheep, turn)
        counts[wdl] += 1
        legal = legal_pairs(wolves, sheep, turn)
        if not legal:
            continue
        pi = build_policy(tb, wolves, sheep, turn, legal)
        pi_vec = np.zeros(625, dtype=np.float16)
        for (f, t), p in zip(legal, pi):
            pi_vec[move_to_idx(f, t)] = p
        X.append(encode(wolves, sheep, turn, legal))
        PI.append(pi_vec)
        MASK.append(move_mask(legal))
        V.append(value_for(wdl, turn))
        n += 1
        if n % report_every == 0:
            rate = report_every / max(1e-9, time.time() - t_last)
            t_last = time.time()
            print(f"[gen] {n}/{args.samples} ({rate:.0f}/s) 分布 和={counts[0]} "
                  f"狼胜={counts[1]} 羊胜={counts[2]}", flush=True)

    X = np.stack(X).astype(np.uint8)
    PI = np.stack(PI).astype(np.float16)
    MASK = np.stack(MASK).astype(np.uint8)
    V = np.asarray(V, dtype=np.float32)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, pi=PI, mask=MASK, v=V)
    print(f"[gen] 完成 {n} 样本 -> {args.out} (耗时 {time.time() - t0:.1f}s)", flush=True)
    print(f"[gen] WDL 分布: 和={counts[0]} 狼胜={counts[1]} 羊胜={counts[2]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "rl", "data", "lang-chi-yang-qi-tablebase-s14"))
    ap.add_argument("--samples", type=int, default=300000)
    ap.add_argument("--out", default=os.path.join(ROOT, "rl", "data", "sl_data.npz"))
    ap.add_argument("--seed", type=int, default=0)
    generate(ap.parse_args())
