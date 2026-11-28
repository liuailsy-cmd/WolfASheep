# -*- coding: utf-8 -*-
"""狼吃羊棋 权威规则(纯 Python 位棋盘版)。

棋盘为 5x5,位置编号 0..24(pos = row*5 + col),row=0 为顶行。
本模块与上游 lang-chi-yang-qi 项目的 solver/rules.py 语义完全一致,
仅增加了 pos_from_name / apply_move / format_move 等便捷函数。

规则(用户确认版):
- 狼 3 只,初始顶行中间三列(bits 1,2,3);
- 羊 15 只,初始第 3~5 行排满(bits 10..24);
- 狼先手,双方轮流,每回合动一个棋子,上下左右走一格;
- 吃子:狼与羊在同一直线且中间恰好隔 1 个空格时,狼跳 2 格落到羊的位置吃掉;
- 终局判定(顺序):
  1) 羊被吃到只剩 3 只 -> 狼胜;
  2) 轮到狼走且狼无任何走法 -> 羊胜;
  3) 轮到羊走且羊无任何走法 -> 狼胜;
- 循环局面 -> 和棋(重复规则不对称:狼可重复,羊必须变招)。
"""
from __future__ import annotations

WOLF = 0
SHEEP = 1

WOLF_WIN = 1   # 狼胜
SHEEP_WIN = 2  # 羊胜
DRAW = 3       # 和棋
ONGOING = 0    # 进行中

WIN_NAMES = {WOLF_WIN: "狼胜", SHEEP_WIN: "羊胜", DRAW: "和棋", ONGOING: "进行中"}

SIZE = 5
N_CELLS = SIZE * SIZE
COLS = "ABCDE"

INIT_WOLVES = (1 << 1) | (1 << 2) | (1 << 3)
INIT_SHEEP = 0
for _r in range(2, 5):
    for _c in range(5):
        INIT_SHEEP |= 1 << (_r * 5 + _c)

ALL_MASK = (1 << N_CELLS) - 1


def _build_neigh():
    n = []
    for p in range(N_CELLS):
        r, c = divmod(p, SIZE)
        lst = []
        if r > 0:
            lst.append(p - SIZE)
        if r < SIZE - 1:
            lst.append(p + SIZE)
        if c > 0:
            lst.append(p - 1)
        if c < SIZE - 1:
            lst.append(p + 1)
        n.append(tuple(lst))
    return tuple(n)


NEIGH = _build_neigh()


def popcount(x: int) -> int:
    return x.bit_count()


def positions(mask: int):
    """返回 mask 中所有置位位置(升序)的列表。"""
    res = []
    while mask:
        lsb = mask & -mask
        res.append(lsb.bit_length() - 1)
        mask ^= lsb
    return res


def wolf_moves(wolves: int, sheep: int):
    """狼的全部走法,返回 [(from, to, is_capture)]。"""
    res = []
    empty = ~(wolves | sheep) & ALL_MASK
    w = wolves
    while w:
        lsb = w & -w
        p = lsb.bit_length() - 1
        w ^= lsb
        r, c = divmod(p, SIZE)
        # 单步走
        for q in NEIGH[p]:
            if (empty >> q) & 1:
                res.append((p, q, False))
        # 跳 2 格吃羊(中间 1 空格)
        if r >= 2:  # 上
            mid, tgt = p - SIZE, p - 2 * SIZE
            if (empty >> mid) & 1 and (sheep >> tgt) & 1:
                res.append((p, tgt, True))
        if r <= SIZE - 3:  # 下
            mid, tgt = p + SIZE, p + 2 * SIZE
            if (empty >> mid) & 1 and (sheep >> tgt) & 1:
                res.append((p, tgt, True))
        if c >= 2:  # 左
            mid, tgt = p - 1, p - 2
            if (empty >> mid) & 1 and (sheep >> tgt) & 1:
                res.append((p, tgt, True))
        if c <= SIZE - 3:  # 右
            mid, tgt = p + 1, p + 2
            if (empty >> mid) & 1 and (sheep >> tgt) & 1:
                res.append((p, tgt, True))
    return res


def sheep_moves(wolves: int, sheep: int):
    """羊的全部走法,返回 [(from, to, is_capture=False)]。"""
    res = []
    empty = ~(wolves | sheep) & ALL_MASK
    s = sheep
    while s:
        lsb = s & -s
        p = lsb.bit_length() - 1
        s ^= lsb
        for q in NEIGH[p]:
            if (empty >> q) & 1:
                res.append((p, q, False))
    return res


def apply_wolf_move(wolves: int, sheep: int, frm: int, to: int):
    w2 = (wolves ^ (1 << frm)) | (1 << to)
    s2 = sheep & ~(1 << to)  # 若目标有羊则吃掉
    return w2, s2


def apply_sheep_move(wolves: int, sheep: int, frm: int, to: int):
    return wolves, (sheep ^ (1 << frm)) | (1 << to)


def apply_move(wolves: int, sheep: int, turn: int, frm: int, to: int):
    """按当前行棋方施加一着,返回新的 (wolves, sheep)。"""
    if turn == WOLF:
        return apply_wolf_move(wolves, sheep, frm, to)
    return apply_sheep_move(wolves, sheep, frm, to)


def outcome(wolves: int, sheep: int, turn: int):
    """终局判定。返回 (是否终局, 结果)。未终局返回 (False, None)。"""
    if popcount(sheep) <= 3:
        return True, WOLF_WIN
    if turn == WOLF:
        if not wolf_moves(wolves, sheep):
            return True, SHEEP_WIN
    else:
        if not sheep_moves(wolves, sheep):
            return True, WOLF_WIN
    return False, None


def pos_name(p: int) -> str:
    """棋盘坐标记号: 列 A-E(左→右) + 行 1-5(下→上),如 C3。"""
    return f"{COLS[p % SIZE]}{SIZE - p // SIZE}"


def pos_from_name(name: str) -> int:
    """pos_name 的逆: 'C3' -> 位置编号。"""
    name = name.strip().upper()
    col = COLS.index(name[0])
    row = SIZE - int(name[1:])
    return row * SIZE + col


def format_move(frm: int, to: int, capture: bool = False) -> str:
    return f"{pos_name(frm)}→{pos_name(to)}{'吃' if capture else ''}"
