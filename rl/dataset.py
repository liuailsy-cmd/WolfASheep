# -*- coding: utf-8 -*-
"""SL 数据集:加载 npz -> torch Dataset + train/val 切分。"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SLDataset(Dataset):
    def __init__(self, X, pi, mask, v):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.pi = torch.from_numpy(pi.astype(np.float32))
        self.mask = torch.from_numpy(mask.astype(bool))
        self.v = torch.from_numpy(v.astype(np.float32))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.pi[i], self.mask[i], self.v[i]


def load_data(path: str, val_frac: float = 0.1, seed: int = 0):
    d = np.load(path)
    X, pi, mask, v = d["X"], d["pi"], d["mask"], d["v"]
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    tr = SLDataset(X[idx[n_val:]], pi[idx[n_val:]], mask[idx[n_val:]], v[idx[n_val:]])
    va = SLDataset(X[idx[:n_val]], pi[idx[:n_val]], mask[idx[:n_val]], v[idx[:n_val]])
    return tr, va
