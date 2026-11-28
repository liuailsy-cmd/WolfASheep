# -*- coding: utf-8 -*-
"""智能体注册表。新增智能体时在此登记,即可通过 /api/move?agent=... 使用。"""
from __future__ import annotations

from .base import Agent, NoLegalMove
from .random import RandomAgent

# 可用智能体映射:名称 -> 构造器(可选参数可透传,如 seed / model_path)
AGENTS = {
    RandomAgent.name: RandomAgent,
}

DEFAULT_AGENT = "random"

# 神经网络智能体(依赖 torch 与已训练的 model.pt;导入失败时静默跳过)
try:
    from .nn_agent import NNNetAgent
    AGENTS[NNNetAgent.name] = NNNetAgent
except Exception:  # noqa: BLE001
    pass


def get_agent(name=None, **kwargs) -> Agent:
    name = name or DEFAULT_AGENT
    if name not in AGENTS:
        raise KeyError(f"未知智能体: {name}")
    return AGENTS[name](**kwargs)


__all__ = ["Agent", "NoLegalMove", "AGENTS", "DEFAULT_AGENT", "get_agent"]
