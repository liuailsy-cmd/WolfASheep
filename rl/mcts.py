# -*- coding: utf-8 -*-
"""纯规则 MCTS(用作 SL 阶段的"专家",生成监督信号)。"""
from __future__ import annotations

import math
import random

from ai.protocol import GameState, Move, legal_moves, terminal_outcome
from ai.rules import WOLF, SHEEP, WOLF_WIN, SHEEP_WIN, DRAW


def value_for(turn: int, result: int) -> float:
    """终局结果 -> 当前行棋方视角的 [-1,+1]。"""
    if result == DRAW:
        return 0.0
    if turn == WOLF:
        return 1.0 if result == WOLF_WIN else -1.0
    return 1.0 if result == SHEEP_WIN else -1.0


def rollout(state: GameState) -> float:
    s = state
    for _ in range(1000):
        over, res = terminal_outcome(s)
        if over:
            return value_for(s.turn, res)
        s = s.after(random.choice(legal_moves(s)))
    return 0.0


class _Node:
    __slots__ = ("state", "move", "parent", "children", "untried", "N", "W")

    def __init__(self, state, move=None, parent=None):
        self.state = state
        self.move = move
        self.parent = parent
        self.children = {}
        self.untried = legal_moves(state)
        self.N = 0
        self.W = 0.0

    def ucb(self, c):
        return self.W / self.N + c * math.sqrt(math.log(self.parent.N + 1) / self.N)


def mcts_policy(state: GameState, n_sim: int = 40, c_puct: float = 1.4):
    """返回 {(from, to): 访问概率}。"""
    root = _Node(state)
    for _ in range(n_sim):
        node = root
        path = [node]
        while not node.untried and node.children:
            node = max(node.children.values(), key=lambda ch: ch.ucb(c_puct))
            path.append(node)
        if node.untried:
            mv = random.choice(node.untried)
            node.untried.remove(mv)
            child = _Node(node.state.after(mv), move=mv, parent=node)
            node.children[(mv.frm, mv.to)] = child
            node = child
            path.append(node)
        v = rollout(node.state)
        for n in reversed(path):
            n.N += 1
            n.W += v
            v = -v

    total = sum(c.N for c in root.children.values())
    if total == 0:
        ms = legal_moves(state)
        if ms:
            return {m.frm * 25 + m.to: 1.0 / len(ms) for m in ms}
        return {}
    return {(f * 25 + t): child.N / total for (f, t), child in root.children.items()}
