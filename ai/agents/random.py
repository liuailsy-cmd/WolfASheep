# -*- coding: utf-8 -*-
"""随机智能体:等概率选择一个合法着法。

这是占位实现——后续将替换为上游项目的逆向破解引擎(96 亿局面表)或
强化学习模型,只需实现相同的 choose_move 接口即可。
"""
from __future__ import annotations

import random

from ..protocol import GameState, Move
from .base import Agent, NoLegalMove


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed=None, **kwargs):
        super().__init__(**kwargs)
        self._rng = random.Random(seed)

    def choose_move(self, state: GameState) -> Move:
        moves = self.legal_moves(state)
        if not moves:
            raise NoLegalMove("没有合法着法")
        return self._rng.choice(moves)
