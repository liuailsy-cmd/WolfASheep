# -*- coding: utf-8 -*-
"""AI 智能体抽象基类。

后续接入真正的破解引擎 / 强化学习模型时,只需继承 Agent 并在
choose_move 中返回一个 Move 即可,无需改动 server 或前端。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..protocol import GameState, Move, legal_moves


class NoLegalMove(Exception):
    """当前局面无合法着法。"""


class Agent(ABC):
    """一个可选子、返回着法的智能体。"""

    #: 智能体唯一名称(用于注册表与 /api/agents、/api/move?agent=...)
    name: str = "agent"

    def __init__(self, **kwargs):
        pass

    @abstractmethod
    def choose_move(self, state: GameState) -> Move:
        """给定局面,返回一着合法着法;无合法着法时抛出 NoLegalMove。"""
        raise NotImplementedError

    def legal_moves(self, state: GameState) -> List[Move]:
        return legal_moves(state)
