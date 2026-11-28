# -*- coding: utf-8 -*-
"""特征编码器:位棋盘局面 -> (C,5,5) 二值平面 + D4 对称变换。

默认 C=16 平面:
  0 wolf | 1 sheep | 2 empty | 3 turn(狼=1) |
  4-7  狼气 1..4 | 8-11 羊气 1..4 |
  12 wolf_cap_from | 13 wolf_cap_to | 14 legal_from | 15 legal_to
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ai import rules

N_PLANES = 16
BOARD = 5


def _liberties(mask: int, occ: int):
    """返回 [(pos, libcount)]。"""
    out = []
    m = mask
    while m:
        lsb = m & -m
        p = lsb.bit_length() - 1
        m ^= lsb
        lib = sum(1 for q in rules.NEIGH[p] if not ((occ >> q) & 1))
        out.append((p, lib))
    return out


def encode(wolves: int, sheep: int, turn: int,
           legal: List[Tuple[int, int]] = None) -> np.ndarray:
    """局面 -> (16,5,5) uint8。legal 为 [(from,to)] 合法着法(未传则用基础着法)。"""
    occ = wolves | sheep
    p = np.zeros((N_PLANES, BOARD, BOARD), dtype=np.uint8)

    w = wolves
    while w:
        lsb = w & -w
        i = lsb.bit_length() - 1
        w ^= lsb
        p[0, i // BOARD, i % BOARD] = 1
    s = sheep
    while s:
        lsb = s & -s
        i = lsb.bit_length() - 1
        s ^= lsb
        p[1, i // BOARD, i % BOARD] = 1
    e = (~occ) & rules.ALL_MASK
    while e:
        lsb = e & -e
        i = lsb.bit_length() - 1
        e ^= lsb
        p[2, i // BOARD, i % BOARD] = 1

    if turn == rules.WOLF:
        p[3, :, :] = 1

    for pos, lib in _liberties(wolves, occ):
        if 1 <= lib <= 4:
            p[3 + lib, pos // BOARD, pos % BOARD] = 1
    for pos, lib in _liberties(sheep, occ):
        if 1 <= lib <= 4:
            p[7 + lib, pos // BOARD, pos % BOARD] = 1

    for f, t, cap in rules.wolf_moves(wolves, sheep):
        if cap:
            p[12, f // BOARD, f % BOARD] = 1
            p[13, t // BOARD, t % BOARD] = 1

    if legal is None:
        legal = base_legal(wolves, sheep, turn)
    for f, t in legal:
        p[14, f // BOARD, f % BOARD] = 1
        p[15, t // BOARD, t % BOARD] = 1
    return p


def base_legal(wolves: int, sheep: int, turn: int):
    if turn == rules.WOLF:
        return [(f, t) for f, t, _ in rules.wolf_moves(wolves, sheep)]
    return [(f, t) for f, t, _ in rules.sheep_moves(wolves, sheep)]


# ---- 动作编码 625 = 25(from) x 25(to) ----
def move_to_idx(frm: int, to: int) -> int:
    return frm * 25 + to


def idx_to_move(i: int) -> Tuple[int, int]:
    return i // 25, i % 25


def move_mask(legal: List[Tuple[int, int]]) -> np.ndarray:
    m = np.zeros(625, dtype=np.uint8)
    for f, t in legal:
        m[move_to_idx(f, t)] = 1
    return m


# ---- D4 对称(8 种) ----
def _symmetries():
    idx = np.arange(25).reshape(BOARD, BOARD)
    perms = []
    seen = set()
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(idx, k)
            if flip:
                t = t[:, ::-1]
            flat = tuple(int(x) for x in t.flatten())
            if flat not in seen:
                seen.add(flat)
                perms.append(np.array(flat, dtype=np.int64))
    return perms


SYMS = _symmetries()


def transform_mask(mask: int, perm: np.ndarray) -> int:
    out = 0
    m = mask
    while m:
        lsb = m & -m
        i = lsb.bit_length() - 1
        m ^= lsb
        out |= 1 << int(perm[i])
    return out
