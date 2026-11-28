# -*- coding: utf-8 -*-
"""解码上游 Rust 强解表库(.wdlz / .dtmz / .oridx)供本项目查询。

格式(源自 Cesium-developer/lang-chi-yang-qi 的 solver_rs/table_storage.py):
- 层内状态索引 idx = (wolf_rank * C(22,s) + sheep_rank) * 2 + turn
    wolf_rank  = 3 狼在 25 格上的组合排名; sheep_rank = 羊在剩余 22 格上的组合排名;
    turn = 0(狼行棋)/ 1(羊行棋)。
- WDL:每状态 2 bit,4 状态/字节,LSB 优先。值:0=和 1=狼胜 2=羊胜。
- ORIDX:每 256 状态一组,存"非和棋累计数"前缀(每 256 组一个 u32 检查点 + 9bit 组增量)。
- DTM:非和棋状态按序排列,bits 位/值(LSB 优先),分块 zlib 压缩。
"""
from __future__ import annotations

import math
import os
import struct
import zlib

import numpy as np

N_CELLS = 25
FREE = 22

WDL_MAGIC = b"WDLZ001\0"
OR_MAGIC = b"ORIDX001"
DTM_MAGIC = b"DTMZ002\0"
WDL_HEADER = struct.Struct("<8sQQIIII")
ENTRY = struct.Struct("<QII")
OR_HEADER = struct.Struct("<8sQIIQII")
DTM_HEADER = struct.Struct("<8sQQB3xIII")
GROUP_STATES = 256
OR_DELTA_BITS = 9


def comb(n, k):
    return math.comb(n, k)


def rank_comb(cells):
    r = 0
    for i, c in enumerate(cells):
        r += comb(c, i + 1)
    return r


def unrank_comb(r, k, n):
    out = [0] * k
    c = n - 1
    for i in range(k - 1, -1, -1):
        while c >= 0 and comb(c, i + 1) > r:
            c -= 1
        out[i] = c
        r -= comb(c, i + 1)
        c -= 1
    return out


def positions_of(mask):
    out = []
    x = mask
    while x:
        lsb = x & -x
        out.append(lsb.bit_length() - 1)
        x ^= lsb
    return sorted(out)


class Tablebase:
    def __init__(self, sheep: int, directory: str):
        self.sheep = sheep
        self.directory = directory
        self.states = 4600 * comb(FREE, sheep)
        self.C22s = comb(FREE, sheep)
        self._load_wdl()
        self._load_oridx()
        self._load_dtm()
        self._group_cache = {}

    def _path(self, name):
        return os.path.join(self.directory, name)

    # ---- WDL ----
    def _load_wdl(self):
        path = self._path(f"wdl_s{self.sheep}.wdlz")
        raw_bytes = self.states // 4
        with open(path, "rb") as f:
            magic, states, rbytes, _, page_count, _, _ = WDL_HEADER.unpack(f.read(WDL_HEADER.size))
            assert magic == WDL_MAGIC and states == self.states and rbytes == raw_bytes
            entries = [ENTRY.unpack(f.read(ENTRY.size)) for _ in range(page_count)]
            buf = bytearray(raw_bytes)
            for page, (off, clen, _) in enumerate(entries):
                f.seek(off)
                data = zlib.decompress(f.read(clen))
                buf[page * (1 << 16):page * (1 << 16) + len(data)] = data
        self.wdl_bytes = np.frombuffer(bytes(buf), dtype=np.uint8)

    # ---- ORIDX ----
    def _load_oridx(self):
        path = self._path(f"dtm_exact_s{self.sheep}.oridx")
        groups = (self.states + GROUP_STATES - 1) // GROUP_STATES
        with open(path, "rb") as f:
            magic, states, _, _, or_count, _, cp_count = OR_HEADER.unpack(f.read(OR_HEADER.size))
            assert magic == OR_MAGIC and states == self.states
            f.read(cp_count * 4)  # checkpoints(冗余校验用,可跳过)
            delta_len = (groups * OR_DELTA_BITS + 7) // 8
            deltas = self._unpack_9bit(f.read(delta_len), groups)
        self.or_count = or_count
        self.groups = groups
        prefix = np.zeros(groups + 1, dtype=np.int64)
        cum = 0
        for g in range(groups):
            cum += deltas[g]
            prefix[g + 1] = cum
        self.prefix = prefix

    @staticmethod
    def _unpack_9bit(data, count):
        vals = [0] * count
        acc = 0
        fill = 0
        i = 0
        for k in range(count):
            while fill < 9:
                acc |= data[i] << fill
                i += 1
                fill += 8
            vals[k] = acc & 0x1FF
            acc >>= 9
            fill -= 9
        return vals

    # ---- DTM ----
    def _load_dtm(self):
        path = self._path(f"dtm_exact_s{self.sheep}.dtmz")
        with open(path, "rb") as f:
            magic, states, or_count, bits, _, _, block_count = DTM_HEADER.unpack(f.read(DTM_HEADER.size))
            assert magic == DTM_MAGIC and states == self.states and or_count == self.or_count
            entries = [ENTRY.unpack(f.read(ENTRY.size)) for _ in range(block_count)]
            buf = bytearray()
            for off, clen, _ in entries:
                f.seek(off)
                buf += zlib.decompress(f.read(clen))
        self.dtm_bytes = np.frombuffer(bytes(buf), dtype=np.uint8)
        self.dtm_bits = bits

    # ---- 索引 ----
    def index(self, wolves: int, sheep: int, turn: int) -> int:
        wolf = positions_of(wolves)
        wset = set(wolf)
        free = [i for i in range(N_CELLS) if i not in wset]
        pos = {cell: k for k, cell in enumerate(free)}
        sh = sorted(pos[p] for p in positions_of(sheep))
        return (rank_comb(wolf) * self.C22s + rank_comb(sh)) * 2 + turn

    def decode(self, wolf_rank: int, sheep_rank: int, turn: int):
        wolf = unrank_comb(wolf_rank, 3, N_CELLS)
        free = [i for i in range(N_CELLS) if i not in set(wolf)]
        sheep = [free[k] for k in unrank_comb(sheep_rank, self.sheep, FREE)]
        wm = sm = 0
        for p in wolf:
            wm |= 1 << p
        for p in sheep:
            sm |= 1 << p
        return wm, sm, turn

    # ---- 查询 ----
    def wdl_at(self, idx: int) -> int:
        b = int(self.wdl_bytes[idx >> 2])
        return (b >> ((idx & 3) * 2)) & 3

    def lookup_wdl(self, wolves: int, sheep: int, turn: int) -> int:
        return self.wdl_at(self.index(wolves, sheep, turn))

    def _group_prefix(self, g: int) -> np.ndarray:
        got = self._group_cache.get(g)
        if got is not None:
            return got
        byte_start = (g * GROUP_STATES) >> 2
        # 最后一组可能不满 64 字节(状态数不是 256 的倍数),补零
        b = np.zeros(64, dtype=np.uint16)
        nbytes = min(64, len(self.wdl_bytes) - byte_start)
        if nbytes > 0:
            b[:nbytes] = self.wdl_bytes[byte_start:byte_start + nbytes].astype(np.uint16)
        wdl = np.empty(256, dtype=np.uint8)
        wdl[0::4] = b & 3
        wdl[1::4] = (b >> 2) & 3
        wdl[2::4] = (b >> 4) & 3
        wdl[3::4] = (b >> 6) & 3
        cum = np.concatenate([[0], np.cumsum(wdl != 0, dtype=np.int64)])
        self._group_cache[g] = cum
        return cum

    def ordinal(self, idx: int) -> int:
        g = idx // GROUP_STATES
        cum = self._group_prefix(g)
        return int(self.prefix[g]) + int(cum[idx % GROUP_STATES])

    def dtm_at_ordinal(self, o: int) -> int:
        bits = self.dtm_bits
        bo = o * bits
        byte_idx = bo >> 3
        bit_in_byte = bo & 7
        nbytes = (bit_in_byte + bits + 7) >> 3
        val = 0
        for i in range(nbytes):
            val |= int(self.dtm_bytes[byte_idx + i]) << (8 * i)
        val >>= bit_in_byte
        return val & ((1 << bits) - 1)

    def lookup_dtm(self, wolves: int, sheep: int, turn: int):
        idx = self.index(wolves, sheep, turn)
        if self.wdl_at(idx) == 0:
            return None  # 和棋无 DTM
        return self.dtm_at_ordinal(self.ordinal(idx))
