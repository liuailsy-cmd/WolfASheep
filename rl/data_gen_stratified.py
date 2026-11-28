# -*- coding: utf-8 -*-
"""从单个表库层做「分层均衡采样」(狼胜/羊胜/和棋按需均衡),生成 SL 数据。

流程:先快速采样+按 WDL 分类(只查 WDL,不建策略)→ 各类取等量 → 再建特征/策略/价值。
用法: python rl/data_gen_stratified.py --sheep 8 --target 40000 --out rl/data/sl_data_s8.npz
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
from rl.data_gen_tablebase import value_for, build_policy, legal_pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate(args):
    t0 = time.time()
    tb = Tablebase(args.sheep, args.dir)
    print(f"[stratified] 加载 s{args.sheep} 耗时 {time.time() - t0:.1f}s, "
          f"states={tb.states}", flush=True)
    rng = np.random.default_rng(args.seed)

    # 1) 采样 + 按 WDL 分类
    buckets = {0: [], 1: [], 2: []}
    total = 0
    while total < args.max_samples:
        wr = int(rng.integers(0, 2300))
        sr = int(rng.integers(0, tb.C22s))
        turn = int(rng.integers(0, 2))
        w, s, _ = tb.decode(wr, sr, turn)
        buckets[tb.lookup_wdl(w, s, turn)].append((w, s, turn))
        total += 1
        nonempty = [c for c in buckets.values() if c]
        if nonempty and all(len(c) >= args.target for c in nonempty):
            break
        if total % 500000 == 0:
            print(f"[sample] {total} 和={len(buckets[0])} 狼={len(buckets[1])} "
                  f"羊={len(buckets[2])}", flush=True)

    # 2) 均衡:样本充足的类各取 target;稀缺类(样本不足 target)全取,不拉低均衡
    sel = []
    for wdl, bucket in buckets.items():
        if len(bucket) >= args.target:
            idx = rng.permutation(len(bucket))[:args.target]
            sel += [bucket[i] for i in idx]
        elif bucket:
            sel += bucket
    rng.shuffle(sel)
    print(f"[balance] 各类原始数量: 和={len(buckets[0])} 狼={len(buckets[1])} "
          f"羊={len(buckets[2])} -> 选出 {len(sel)} 样本", flush=True)

    # 3) 建特征/策略/价值
    X, PI, MASK, V = [], [], [], []
    for k, (w, s, turn) in enumerate(sel):
        legal = legal_pairs(w, s, turn)
        if not legal:
            continue
        pi = build_policy(tb, w, s, turn, legal)
        piv = np.zeros(625, dtype=np.float16)
        for (f, t), p in zip(legal, pi):
            piv[move_to_idx(f, t)] = p
        X.append(encode(w, s, turn, legal))
        PI.append(piv)
        MASK.append(move_mask(legal))
        V.append(value_for(tb.lookup_wdl(w, s, turn), turn))
        if (k + 1) % 20000 == 0:
            print(f"[build] {k + 1}/{len(sel)} ({time.time() - t0:.0f}s)", flush=True)

    X = np.stack(X).astype(np.uint8)
    PI = np.stack(PI).astype(np.float16)
    MASK = np.stack(MASK).astype(np.uint8)
    V = np.asarray(V, dtype=np.float32)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, pi=PI, mask=MASK, v=V)
    print(f"[stratified] 完成 {len(V)} 样本 -> {args.out} (耗时 {time.time() - t0:.1f}s)", flush=True)
    print(f"[stratified] 价值分布: 和={int((V == 0.0).sum())} "
          f"+1={int((V == 1.0).sum())} -1={int((V == -1.0).sum())}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheep", type=int, default=8)
    ap.add_argument("--dir", default=os.path.join(ROOT, "rl", "data", "lang-chi-yang-qi-tablebase-s08"))
    ap.add_argument("--target", type=int, default=40000)
    ap.add_argument("--max-samples", type=int, default=4000000)
    ap.add_argument("--out", default=os.path.join(ROOT, "rl", "data", "sl_data_s8.npz"))
    ap.add_argument("--seed", type=int, default=0)
    generate(ap.parse_args())
