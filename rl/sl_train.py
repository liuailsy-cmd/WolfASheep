# -*- coding: utf-8 -*-
"""阶段一:监督学习(SL)。

损失 = 策略交叉熵(带合法掩码) + λ_v·价值MSE,AdamW + Cosine 调度。
指标:top-1 / top-3 策略命中率、价值 MAE。
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from rl.common import Logger, seed_all, save_json
from rl.model import PolicyValueNet, masked_logits, greedy_action, count_params
from rl.dataset import load_data


def evaluate(net, loader, device):
    net.eval()
    top1 = top3 = 0
    mae = 0.0
    n = 0
    with torch.no_grad():
        for X, pi, mask, v in loader:
            X = X.to(device)
            logits, vpred = net(X)
            pred = greedy_action(logits, mask.to(device))
            expert = pi.argmax(dim=1).to(device)
            top1 += (pred == expert).sum().item()
            # top-3
            l = masked_logits(logits, mask.to(device))
            topk = l.topk(3, dim=1).indices
            top3 += (topk == expert.unsqueeze(1)).any(dim=1).sum().item()
            mae += (vpred.cpu() - v).abs().sum().item()
            n += X.shape[0]
    net.train()
    return top1 / n, top3 / n, mae / n


def train(args):
    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SL] device={device}")

    tr, va = load_data(args.data, args.val_frac, args.seed)
    print(f"[SL] train={len(tr)} val={len(va)}")

    net = PolicyValueNet(in_channels=16, filters=args.filters, n_layers=args.layers).to(device)
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=device)
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        print(f"[SL] 从 {args.init} 热启动")
    print(f"[SL] 参数量={count_params(net)}")

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

    os.makedirs(args.out_dir, exist_ok=True)
    logger = Logger(os.path.join(args.out_dir, "sl_run"), use_tensorboard=not args.no_tb)
    ckpt_path = os.path.join(args.out_dir, "sl_policy.pt")

    train_loader = DataLoader(tr, batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(va, batch_size=args.batch, shuffle=False)

    global_step = 0
    for epoch in range(args.epochs):
        t0 = time.time()
        net.train()
        tot = 0.0
        for X, pi, mask, v in train_loader:
            X, pi, mask, v = X.to(device), pi.to(device), mask.to(device), v.to(device)
            logits, vpred = net(X)
            l = masked_logits(logits, mask)
            logp = torch.log_softmax(l, dim=1)
            loss_pi = -(pi * logp).sum(dim=1).mean()
            loss_v = ((vpred - v) ** 2).mean()
            loss = loss_pi + args.lambda_v * loss_v
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            logger.log(global_step, loss_pi=loss_pi.item(), loss_v=loss_v.item(),
                       loss=loss.item(), lr=sched.get_last_lr()[0])
            tot += loss.item()
            global_step += 1

        a1, a3, mae = evaluate(net, val_loader, device)
        msg = (f"[SL] epoch {epoch + 1}/{args.epochs} loss={tot / len(train_loader):.4f} "
               f"val top1={a1:.4f} top3={a3:.4f} mae={mae:.4f} "
               f"({time.time() - t0:.1f}s)")
        print(msg, flush=True)
        logger.log(global_step, val_top1=a1, val_top3=a3, val_mae=mae, epoch=epoch + 1)

    torch.save({"state_dict": net.state_dict(),
                "args": vars(args)}, ckpt_path)
    save_json(os.path.join(args.out_dir, "sl_args.json"), vars(args))
    print(f"[SL] 已保存 {ckpt_path}")
    logger.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rl/data/sl_data.npz")
    ap.add_argument("--out-dir", default="rl/checkpoints")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lambda-v", type=float, default=0.1)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--init", default=None, help="从检查点热启动")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tb", action="store_true")
    train(ap.parse_args())
