# -*- coding: utf-8 -*-
"""神经网络智能体:加载训练好的模型,接入现有 /api/move 协议(替换随机)。

用法:训练完成后 `python rl/export.py --ckpt rl/checkpoints/best.pt`,
再用 agent="nn" 调用(或把 ai/agents/__init__.py 的 DEFAULT_AGENT 改为 "nn")。
"""
from __future__ import annotations

import os

from ..protocol import GameState, Move, legal_moves
from .base import Agent, NoLegalMove

DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "rl", "checkpoints", "model.pt",
)


class NNNetAgent(Agent):
    name = "nn"

    def __init__(self, model_path=None, temperature=0.0, filters=64, layers=12, **kwargs):
        super().__init__(**kwargs)
        import torch
        from rl.model import PolicyValueNet, masked_probs, sample_action, greedy_action
        from rl.features import encode, move_mask, idx_to_move

        self._torch = torch
        self._encode = encode
        self._move_mask = move_mask
        self._idx_to_move = idx_to_move
        self._masked_probs = masked_probs
        self._sample_action = sample_action
        self._greedy_action = greedy_action
        self._temperature = temperature

        model_path = model_path or os.environ.get("WS_MODEL") or DEFAULT_MODEL
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型不存在: {model_path}(请先训练并 export)")

        ck = torch.load(model_path, map_location="cpu")
        state_dict = ck["state_dict"] if "state_dict" in ck else ck
        if isinstance(ck, dict):
            filters = int(ck.get("filters", filters))
            layers = int(ck.get("layers", layers))
        self._net = PolicyValueNet(16, filters, layers)
        self._net.load_state_dict(state_dict)
        self._net.eval()

    def choose_move(self, state: GameState) -> Move:
        import torch

        moves = legal_moves(state)
        if not moves:
            raise NoLegalMove("没有合法着法")

        pairs = [(m.frm, m.to) for m in moves]
        feats = self._encode(state.wolves, state.sheep, state.turn, pairs)
        mask = self._move_mask(pairs)
        x = torch.from_numpy(feats).unsqueeze(0).float()
        m = torch.from_numpy(mask).unsqueeze(0).bool()
        with torch.no_grad():
            logits, _ = self._net(x)

        if self._temperature <= 0:
            a = int(self._greedy_action(logits, m).item())
        else:
            probs = self._masked_probs(logits, m) ** (1.0 / self._temperature)
            probs /= probs.sum(1, keepdim=True)
            a = int(self._sample_action(probs).item())

        f, t = self._idx_to_move(a)
        cap = (state.turn == 0) and bool((state.sheep >> t) & 1)
        return Move(f, t, cap)
