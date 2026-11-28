# -*- coding: utf-8 -*-
"""狼吃羊棋 AI 包:规则 + 协议 + 可插拔智能体。"""
from . import rules, protocol
from .protocol import GameState, Move, legal_moves, outcome, detect_draw
from .agents import AGENTS, DEFAULT_AGENT, get_agent

__all__ = [
    "rules",
    "protocol",
    "GameState",
    "Move",
    "legal_moves",
    "outcome",
    "detect_draw",
    "AGENTS",
    "DEFAULT_AGENT",
    "get_agent",
]
