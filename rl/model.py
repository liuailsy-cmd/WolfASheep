# -*- coding: utf-8 -*-
"""策略-价值双头网络(12 层 CNN-like 主干,参照 AlphaGo 初始版)。

策略头:1×1 卷积(主干→25 通道),reshape 成 (from=25, to=25) logits。
价值头:1×1 卷积(主干→1 通道) → FC(64) → tanh。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import math


class PolicyValueNet(nn.Module):
    def __init__(self, in_channels: int = 16, filters: int = 64, n_layers: int = 12):
        super().__init__()
        trunk = [nn.Conv2d(in_channels, filters, 3, padding=1), nn.ReLU()]
        for _ in range(n_layers - 1):
            trunk += [nn.Conv2d(filters, filters, 3, padding=1), nn.ReLU()]
        self.trunk = nn.Sequential(*trunk)
        self.policy_conv = nn.Conv2d(filters, 25, 1)
        self.value_conv = nn.Conv2d(filters, 1, 1)
        self.value_fc = nn.Sequential(
            nn.Linear(25, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh()
        )

    def forward(self, x):
        h = self.trunk(x)
        logits = self.policy_conv(h).reshape(x.shape[0], 25, 25)  # (B, from, to)
        vh = self.value_conv(h).reshape(x.shape[0], 25)
        v = self.value_fc(vh).squeeze(-1)
        return logits, v


# ---- 动作掩码与采样工具 ----
def masked_logits(logits, mask):
    """logits (B,25,25), mask (B,625) bool -> (B,625) 非法置 -1e9。"""
    B = logits.shape[0]
    l = logits.reshape(B, 625).clone()
    l = l.masked_fill(~mask.reshape(B, 625), -1e9)
    return l


def masked_probs(logits, mask):
    return torch.softmax(masked_logits(logits, mask), dim=1)


def sample_action(probs):
    """probs (B,625) -> (B,) 采样动作索引。"""
    return torch.multinomial(probs, 1).squeeze(-1)


def policy_probs(logits, mask, temperature=1.0):
    """合法动作上的多项分布；缩放 logits 避免概率幂运算下溢，温度必须为正。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('采样温度必须是有限正数')
    return masked_probs(logits / temperature, mask)


def greedy_action(logits, mask):
    return masked_logits(logits, mask).argmax(dim=1)


def count_params(net):
    return sum(p.numel() for p in net.parameters())
