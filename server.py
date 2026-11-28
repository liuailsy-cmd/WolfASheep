# -*- coding: utf-8 -*-
"""狼吃羊棋 Web 服务器(仅标准库,无需 pip 安装)。

功能:
  - 静态托管 web/ 前端(游戏界面);
  - POST /api/move    让 AI 计算一步(默认 random,可用 agent 字段切换);
  - POST /api/legal   返回当前局面全部合法着法(调试用);
  - GET  /api/agents  列出可用智能体。

启动: python server.py [端口]
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ai import protocol
from ai.agents import AGENTS, DEFAULT_AGENT, get_agent
from ai.agents.base import NoLegalMove

WEB_DIR = os.path.join(HERE, "web")
HUMAN_GAMES = os.path.join(HERE, "rl", "data", "human_games.jsonl")
ROOM_GAMES = os.path.join(HERE, "rl", "data", "room_games.jsonl")

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def json_response(handler: BaseHTTPRequestHandler, status: int, obj):
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    server_version = "WolfSheep/1.0"

    def log_message(self, fmt, *args):  # 静默访问日志,避免刷屏
        if os.environ.get("WS_VERBOSE"):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    # -- 工具 -----------------------------------------------------------------
    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _parse_state(self, body: dict) -> protocol.GameState:
        try:
            return protocol.GameState.from_json(body)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"局面数据非法: {exc}") from exc

    # -- HTTP 方法 -------------------------------------------------------------
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/move":
            self._api_move()
            return
        if path == "/api/legal":
            self._api_legal()
            return
        if path == "/api/record_game":
            self._api_record_game()
            return
        if path == "/api/create_room":
            self._api_create_room()
            return
        if path.startswith("/api/room/") and path.endswith("/join"):
            self._api_room_join(path)
            return
        if path.startswith("/api/room/") and path.endswith("/move"):
            self._api_room_move(path)
            return
        json_response(self, 404, {"error": "not found"})

    def do_GET(self):
        path = urlparse(self.path).path
        if path.startswith("/api/room/"):
            parts = path[len("/api/room/"):].rstrip("/").split("/")
            if len(parts) == 1 and parts[0]:
                self._api_room_state(parts[0])
                return
        # 回退到静态文件服务
        if path == "/api/agents":
            json_response(self, 200, {"agents": list(AGENTS.keys()), "default": DEFAULT_AGENT})
            return
        if path == "/":
            path = "/index.html"
        if path.startswith("/web/"):
            path = path[len("/web/"):]
        self._serve_static(path.lstrip("/"))

    # -- 接口实现 -------------------------------------------------------------
    def _serve_static(self, rel: str):
        fp = os.path.normpath(os.path.join(WEB_DIR, rel))
        if not fp.startswith(os.path.abspath(WEB_DIR)):  # 防目录穿越
            self.send_error(403)
            return
        if not os.path.isfile(fp):
            self.send_error(404)
            return
        ext = os.path.splitext(fp)[1].lower()
        ctype = MIME.get(ext, "application/octet-stream")
        with open(fp, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _api_move(self):
        body = self._read_json()
        agent_name = str(body.get("agent") or DEFAULT_AGENT)
        try:
            state = self._parse_state(body)
            agent = get_agent(agent_name)
            mv = agent.choose_move(state)
            json_response(self, 200, {
                "from": mv.frm,
                "to": mv.to,
                "capture": mv.capture,
                "name": mv.name,
                "agent": agent.name,
            })
        except NoLegalMove:
            json_response(self, 200, {
                "from": None, "to": None, "capture": False,
                "agent": agent_name, "noMove": True,
            })
        except KeyError as exc:
            json_response(self, 404, {"error": str(exc)})
        except ValueError as exc:
            json_response(self, 400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            json_response(self, 500, {"error": str(exc)})

    def _api_legal(self):
        body = self._read_json()
        try:
            state = self._parse_state(body)
            moves = protocol.legal_moves(state)
            json_response(self, 200, {
                "turn": protocol.TURN_JSON[state.turn],
                "moves": [m.to_json() for m in moves],
            })
        except ValueError as exc:
            json_response(self, 400, {"error": str(exc)})

    def _api_record_game(self):
        """落盘一局对弈(人机对局):追加到 rl/data/human_games.jsonl。"""
        body = self._read_json()
        moves = body.get("moves") or []
        result = body.get("result")
        if not moves or result is None:
            json_response(self, 400, {"error": "moves 或 result 缺失"})
            return
        record = {"moves": moves, "result": int(result), "human": bool(body.get("human", True))}
        if body.get("manual"):
            record["manual"] = True
        if body.get("resigned") is not None:
            record["resigned"] = body["resigned"]
        os.makedirs(os.path.dirname(HUMAN_GAMES), exist_ok=True)
        try:
            with open(HUMAN_GAMES, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n = sum(1 for _ in open(HUMAN_GAMES, encoding="utf-8"))
        except OSError as exc:
            json_response(self, 500, {"error": str(exc)})
            return
        json_response(self, 200, {"recorded": True, "games": n})

    # -- 联机双人房间 -----------------------------------------------------------
    def _api_create_room(self):
        room = create_room()
        json_response(self, 200, {"room_id": room["id"],
                                  **player_snapshot(room, room["host_side"])})

    def _api_room_join(self, path: str):
        room_id = path[len("/api/room/"):-len("/join")]
        body = self._read_json()
        with rooms_lock:
            room = rooms.get(room_id)
            if not room:
                json_response(self, 404, {"error": "房间不存在或已过期"})
                return
            token = body.get("token")
            side = next((s for s, t in room["players"].items() if t == token), None)
            if side is None:
                json_response(self, 403, {"error": "缺少有效身份链接，请让邀请方重新复制邀请链接"})
                return
            room["joined"][side] = True
            room["touched"] = time.time()
            json_response(self, 200, player_snapshot(room, side))

    def _api_room_state(self, room_id: str):
        with rooms_lock:
            room = rooms.get(room_id)
            if not room:
                json_response(self, 404, {"error": "房间不存在或已过期"})
                return
            json_response(self, 200, room_snapshot(room))

    def _api_room_move(self, path: str):
        with rooms_lock:
            self._apply_room_move(path)

    def _apply_room_move(self, path: str):
        room_id = path[len("/api/room/"):-len("/move")]
        room = rooms.get(room_id)
        if not room:
            json_response(self, 404, {"error": "房间不存在或已过期"})
            return
        body = self._read_json()
        side = next((s for s, token in room["players"].items()
                     if token == body.get("token")), None)
        if side is None:
            json_response(self, 403, {"error": "玩家身份无效，请重新加入房间"})
            return
        if room["result"] is not None or not all(room["joined"].values()):
            json_response(self, 409, {"error": "对局已结束或对手尚未加入"})
            return
        if body.get("ply") != room["ply"]:
            json_response(self, 409, {"error": "棋盘已更新，请等待同步后再走"})
            return
        try:
            frm, to = int(body["from"]), int(body["to"])
        except (KeyError, TypeError, ValueError):
            json_response(self, 400, {"error": "走子坐标无效"})
            return
        # 校验轮次
        expected = "W" if room["turn"] == 0 else "S"
        if side != expected:
            json_response(self, 403, {"error": f"不是你的轮次(当前应为 {expected})"})
            return
        # 校验合法性
        state = protocol.GameState(room["wolves"], room["sheep"], room["turn"], room["ply"], tuple(room["history"]))
        legal = protocol.legal_moves(state)
        if not any(m.frm == frm and m.to == to for m in legal):
            json_response(self, 400, {"error": "非法走法"})
            return
        # 执行走子
        move = next(m for m in legal if m.frm == frm and m.to == to)
        new_state = state.after(move)
        room["wolves"], room["sheep"], room["turn"], room["ply"] = (
            new_state.wolves, new_state.sheep, new_state.turn, new_state.ply)
        room["moves"].append({"wolves": state.wolves, "sheep": state.sheep, "turn": state.turn,
                               "from": frm, "to": to, "capture": move.capture})
        room["history"] = list(new_state.history)
        room["touched"] = time.time()
        # 检查终局
        over, res = protocol.terminal_outcome(new_state)
        if over:
            room["result"] = res
            # 落盘联机对局记录
            record = {"moves": list(room["moves"]), "result": res, "human": True,
                      "mode": "pvp"}
            _save_game_record(ROOM_GAMES, record)
        json_response(self, 200, {"ok": True, **room_snapshot(room)})


def _save_game_record(path: str, record: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -- 联机双人房间管理 (内存) ------------------------------------------------
rooms: dict[str, dict] = {}
rooms_lock = threading.Lock()
ROOM_TTL = 3600  # 1 小时未活动自动清理


def _cleanup_rooms():
    now = time.time()
    with rooms_lock:
        stale = [rid for rid, r in rooms.items() if now - r.get("touched", r["created"]) > ROOM_TTL]
        for rid in stale:
            del rooms[rid]


def create_room() -> dict:
    _cleanup_rooms()
    rid = secrets.token_hex(4)
    host_side = secrets.choice(("W", "S"))
    room = {
        "id": rid,
        "wolves": 14,  # 3 狼位: bit 0,1,2 (位置 0-24)
        "sheep": 33553408,  # 15 羊 in positions 10-24
        "turn": 0,  # 0=狼, 1=羊
        "ply": 0,
        "moves": [],
        "players": {"W": secrets.token_urlsafe(24), "S": secrets.token_urlsafe(24)},
        "host_side": host_side,
        "joined": {"W": host_side == "W", "S": host_side == "S"},
        "history": [],
        "result": None,
        "created": time.time(),
        "touched": time.time(),
    }
    with rooms_lock:
        rooms[rid] = room
    return room


def room_snapshot(room):
    """Public room state; player credentials never leave their own join response."""
    return {k: room[k] for k in ("wolves", "sheep", "turn", "ply", "history", "moves", "result")} | {
        "players": dict(room["joined"]),
        "move_count": len(room["moves"]), "over": room["result"] is not None,
    }


def player_snapshot(room, side):
    guest_side = "S" if room["host_side"] == "W" else "W"
    return {**room_snapshot(room), "side": side, "token": room["players"][side],
            "role": "host" if side == room["host_side"] else "guest",
            "invite_token": room["players"][guest_side]}


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"狼吃羊棋服务已启动: http://127.0.0.1:{port}/")
    print(f"可用智能体: {', '.join(AGENTS.keys())}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
