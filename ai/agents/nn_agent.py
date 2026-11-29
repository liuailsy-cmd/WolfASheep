# -*- coding: utf-8 -*-
"""服务端神经网络智能体：加载权重，在合法动作策略上进行多项分布采样。

由 backend.GameService 经 get_agent("nn") 调用；WS_MODEL 可指定部署权重路径。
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

    def __init__(self, model_path=None, temperature=1.0, filters=64, layers=12, **kwargs):
        """加载策略价值网络；默认温度1，以多项分布代替贪心推理。"""
        super().__init__(**kwargs)
        import torch
        from rl.model import PolicyValueNet, policy_probs, sample_action
        from rl.features import encode, move_mask, idx_to_move

        self._torch = torch
        self._encode = encode
        self._move_mask = move_mask
        self._idx_to_move = idx_to_move
        self._policy_probs = policy_probs
        self._sample_action = sample_action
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
        """编码服务端局面、屏蔽非法动作并采样一着合法走法。"""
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

        probs = self._policy_probs(logits, m, self._temperature)
        a = int(self._sample_action(probs).item())

        f, t = self._idx_to_move(a)
        cap = (state.turn == 0) and bool((state.sheep >> t) & 1)
        return Move(f, t, cap)
