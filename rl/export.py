# -*- coding: utf-8 -*-
"""导出部署用检查点(纯 state_dict,供 ai/agents/nn_agent.py 加载)。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def export(ckpt_path: str, out_path: str, filters: int = 64, layers: int = 12):
    ck = torch.load(ckpt_path, map_location="cpu")
    state_dict = ck["state_dict"] if "state_dict" in ck else ck
    # 优先从检查点里读取网络超参
    if isinstance(ck, dict) and "args" in ck and isinstance(ck["args"], dict):
        filters = int(ck["args"].get("filters", filters))
        layers = int(ck["args"].get("layers", layers))
    payload = {"state_dict": state_dict, "filters": filters, "layers": layers}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(payload, out_path)
    print(f"[export] 已导出 {out_path} (filters={filters}, layers={layers})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="rl/checkpoints/best.pt")
    ap.add_argument("--out", default="rl/checkpoints/model.pt")
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    a = ap.parse_args()
    export(a.ckpt, a.out, a.filters, a.layers)
