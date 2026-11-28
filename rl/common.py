# -*- coding: utf-8 -*-
"""通用工具:随机种子、结构化日志(TensorBoard + JSONL + matplotlib)。"""
from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Logger:
    """同时写 JSONL 结构化日志 + TensorBoard 标量。"""

    def __init__(self, run_dir: str, use_tensorboard: bool = True):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self._jsonl = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")
        self._tb = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb = SummaryWriter(log_dir=os.path.join(run_dir, "tb"))
            except Exception:  # noqa: BLE001
                self._tb = None

    def log(self, step: int, **kwargs):
        rec = {"step": int(step), "ts": time.time(), **kwargs}
        self._jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._jsonl.flush()
        if self._tb is not None:
            for k, v in kwargs.items():
                if isinstance(v, (int, float)):
                    self._tb.add_scalar(k, v, step)

    def close(self):
        self._jsonl.close()
        if self._tb is not None:
            self._tb.close()


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
