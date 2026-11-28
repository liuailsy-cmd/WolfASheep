"""HTTP regressions for two-player room ownership, turns, and concurrency."""
import concurrent.futures
import json
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.error
import urllib.request

import server
from ai import protocol


class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join()

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as response:
            return response.code, json.load(response)

    def test_two_players_refresh_turns_history_and_duplicate_requests(self):
        with patch.object(server.secrets, "choice", return_value="W"):
            _, host = self.request("/api/create_room", {})
        path = "/api/room/" + host["room_id"]
        move = {"token": host["token"], "from": 2, "to": 12, "ply": 0}
        self.assertEqual(self.request(path + "/move", move)[0], 409)
        _, guest = self.request(path + "/join", {"token": host["invite_token"]})
        self.assertEqual((host["side"], guest["side"]), ("W", "S"))
        self.assertNotEqual(host["token"], guest["token"])
        self.assertEqual(self.request(path + "/join", {})[0], 403)
        _, restored = self.request(path + "/join", {"token": host["token"]})
        self.assertEqual(restored["side"], "W")
        self.assertEqual(self.request(path + "/move", {**move, "token": "fake", "side": "W"})[0], 403)
        self.assertEqual(self.request(path + "/move", {**move, "token": guest["token"]})[0], 403)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: self.request(path + "/move", move), range(2)))
        self.assertEqual(sorted(r[0] for r in results), [200, 409])
        _, state = self.request(path)
        self.assertEqual((state["ply"], state["turn"], len(state["history"])), (1, 1, 1))
        self.assertNotIn(host["token"], json.dumps(state))
        self.assertNotIn(guest["token"], json.dumps(state))
        position = protocol.GameState(state["wolves"], state["sheep"], state["turn"],
                                      state["ply"], tuple(state["history"]))
        reply = protocol.legal_moves(position)[0]
        status, state = self.request(path + "/move", {"token": guest["token"],
            "from": reply.frm, "to": reply.to, "ply": 1})
        self.assertEqual(status, 200)
        self.assertEqual((state["ply"], state["turn"], len(state["moves"])), (2, 0, 2))
        self.assertEqual(len(state["history"]), 2)
        with server.rooms_lock:
            server.rooms[host["room_id"]]["result"] = 3
        self.assertEqual(self.request(path + "/move", {**move, "ply": 2})[0], 409)

    def test_invite_link_has_stable_identity_and_finished_game_is_shared(self):
        with patch.object(server.secrets, "choice", return_value="W"):
            _, host = self.request("/api/create_room", {})
        path = "/api/room/" + host["room_id"]
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            joins = list(pool.map(lambda _: self.request(path + "/join", {"token": host["invite_token"]}), range(2)))
        self.assertEqual([status for status, _ in joins], [200, 200])
        self.assertEqual(joins[0][1]["token"], joins[1][1]["token"])
        with server.rooms_lock:
            server.rooms[host["room_id"]]["ply"] = 239
        with tempfile.TemporaryDirectory() as tmp:
            record_path = str(Path(tmp) / "games.jsonl")
            with patch.object(server, "ROOM_GAMES", record_path):
                status, state = self.request(path + "/move", {
                    "token": host["token"], "from": 2, "to": 12, "ply": 239})
            self.assertEqual(status, 200)
            self.assertTrue(state["over"])
            self.assertEqual(state["result"], 3)
            self.assertTrue(self.request(path)[1]["over"])
            record = Path(record_path).read_text(encoding="utf-8")
            self.assertNotIn(host["token"], record)
            self.assertEqual(len(record.splitlines()), 1)

    def test_both_random_assignments_and_role_tampering(self):
        for host_side in ("W", "S"):
            with self.subTest(host_side=host_side):
                with patch.object(server.secrets, "choice", return_value=host_side):
                    _, host = self.request("/api/create_room", {})
                path = "/api/room/" + host["room_id"]
                self.assertEqual(host["side"], host_side)
                self.assertEqual(host["role"], "host")
                self.assertFalse(all(host["players"].values()))
                _, guest = self.request(path + "/join", {
                    "token": host["invite_token"], "role": "host", "side": host_side})
                self.assertEqual(guest["side"], "S" if host_side == "W" else "W")
                self.assertEqual(guest["role"], "guest")
                _, restored = self.request(path + "/join", {"token": host["token"]})
                self.assertEqual(restored["side"], host_side)
                self.assertEqual(self.request(path + "/join", {"token": "fake"})[0], 403)


if __name__ == "__main__":
    unittest.main()
