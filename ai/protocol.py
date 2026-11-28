# -*- coding: utf-8 -*-
"""对弈协议与状态类型:AI 与前端之间唯一的 JSON 数据契约。

契约(详见 README.md):
  局面 GameState -> {"wolves": int, "sheep": int, "turn": "W"|"S",
                    "ply": int, "history": [str]}
  着法 Move      -> {"from": int, "to": int, "capture": bool}

后续接入真正的破解引擎 / 强化学习模型时,保持本契约不变即可无缝替换。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from . import rules
from .rules import WOLF, SHEEP

TURN_JSON = {WOLF: "W", SHEEP: "S"}
TURN_FROM_JSON = {"W": WOLF, "S": SHEEP}


@dataclass(frozen=True)
class Move:
    """一着棋。frm/to 为位置编号 0..24。"""
    frm: int
    to: int
    capture: bool = False

    def to_json(self) -> dict:
        return {"from": self.frm, "to": self.to, "capture": self.capture}

    @classmethod
    def from_json(cls, d: dict) -> "Move":
        return cls(int(d["from"]), int(d["to"]), bool(d.get("capture", False)))

    @property
    def name(self) -> str:
        return rules.format_move(self.frm, self.to, self.capture)


def history_key(wolves: int, sheep: int, turn: int) -> str:
    """局面的规范键(用于重复局面检测)。"""
    return f"{wolves}:{sheep}:{turn}"


@dataclass
class GameState:
    """一个完整对弈局面。history 为走到当前局面之前已经出现过的局面键序列。"""
    wolves: int = rules.INIT_WOLVES
    sheep: int = rules.INIT_SHEEP
    turn: int = WOLF
    ply: int = 0
    history: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def key(self) -> str:
        return history_key(self.wolves, self.sheep, self.turn)

    def after(self, mv: Move) -> "GameState":
        """施加一着后的新局面(不校验合法性)。"""
        w2, s2 = rules.apply_move(self.wolves, self.sheep, self.turn, mv.frm, mv.to)
        return GameState(
            wolves=w2, sheep=s2, turn=1 - self.turn,
            ply=self.ply + 1, history=tuple(self.history) + (self.key,),
        )

    def to_json(self) -> dict:
        return {
            "wolves": self.wolves,
            "sheep": self.sheep,
            "turn": TURN_JSON[self.turn],
            "ply": self.ply,
            "history": list(self.history),
        }

    @classmethod
    def from_json(cls, d: dict) -> "GameState":
        turn = TURN_FROM_JSON.get(str(d.get("turn", "W")).upper(), WOLF)
        return cls(
            wolves=int(d["wolves"]),
            sheep=int(d["sheep"]),
            turn=turn,
            ply=int(d.get("ply", 0)),
            history=tuple(str(x) for x in (d.get("history") or [])),
        )


def legal_moves(state: GameState) -> List[Move]:
    """当前局面全部合法着法(已考虑"羊必须变招"的不对称重复规则)。

    重复规则不对称:狼可以重复走回历史局面,羊不得走回任何已出现局面。
    """
    if state.turn == WOLF:
        raw = rules.wolf_moves(state.wolves, state.sheep)
    else:
        raw = rules.sheep_moves(state.wolves, state.sheep)

    moves = [Move(f, t, c) for f, t, c in raw]

    if state.turn == SHEEP and state.history:
        seen = set(state.history)
        moves = [m for m in moves if state.after(m).key not in seen]
    return moves


def outcome(state: GameState):
    """返回 (是否终局, 结果)。仅覆盖胜负;和棋由 detect_draw 另行判定。"""
    return rules.outcome(state.wolves, state.sheep, state.turn)


def detect_draw(state: GameState, max_plies: int = 240) -> bool:
    """三重复 / 超长对局 -> 和棋。"""
    if state.ply >= max_plies:
        return True
    # 三重复:当前局面键在历史中已出现 >= 2 次(即含本次共 3 次)
    if state.history.count(state.key) >= 2:
        return True
    return False


def terminal_outcome(state: GameState, max_plies: int = 240):
    """终局判定(含重复/限步):返回 (是否终局, 结果)。

    与前端 game.js 的 gameStatus 语义一致,供智能体 / 服务端复用。
    顺序:羊剩 3 只狼胜 -> 当前行棋方无合法着法则负 -> 三重复/超长和棋。
    """
    from .rules import WOLF, WOLF_WIN, SHEEP_WIN, DRAW, popcount

    if popcount(state.sheep) <= 3:
        return True, WOLF_WIN
    if not legal_moves(state):
        return True, SHEEP_WIN if state.turn == WOLF else WOLF_WIN
    if detect_draw(state, max_plies=max_plies):
        return True, DRAW
    return False, None
