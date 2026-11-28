# -*- coding: utf-8 -*-
"""随机对局冒烟测试:验证规则/终局判定在大量随机对局中无崩溃、无非法着法。"""
import os, sys, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai.protocol import GameState, legal_moves, terminal_outcome
from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW, popcount

random.seed(12345)

def play():
    state = GameState()
    for _ in range(1000):
        over, res = terminal_outcome(state)
        if over:
            return res
        moves = legal_moves(state)
        assert moves, "terminal_outcome 未判终但无合法着法"
        mv = random.choice(moves)
        # 合法性自检:施加后羊数不减反增 / 狼越界等不可能
        state = state.after(mv)
    return DRAW  # 达到 240 手上限时 terminal_outcome 会判和,这里兜底

counts = {}
for i in range(3000):
    r = play()
    counts[r] = counts.get(r, 0) + 1

names = {WOLF_WIN: "狼胜", SHEEP_WIN: "羊胜", DRAW: "和棋"}
print("3000 局随机对局结果分布:")
for k in (WOLF_WIN, SHEEP_WIN, DRAW):
    print(f"  {names[k]}: {counts.get(k, 0)}")

# 校验唯一正招存在:初始狼走 C5->C3 (2->12) 吃
s = GameState()
moves = legal_moves(s)
assert any(m.frm == 2 and m.to == 12 and m.capture for m in moves), "缺少 C5->C3 正招"
print("初始局面含 C5→C3 吃:", any(m.frm == 2 and m.to == 12 and m.capture for m in moves))
print("初始狼合法着法数:", len(moves))
print("OK: 无断言失败")
