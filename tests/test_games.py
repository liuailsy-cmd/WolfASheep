"""验证服务端权威落子、持久化、轮次、并发、归档和 HTTP 边界。"""
import concurrent.futures
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from ai.protocol import GameState, legal_moves
from backend.errors import GameError
from backend.http import create_server
from backend.repository import GameRepository
from backend.service import GameService


class GameTests(unittest.TestCase):
    """使用临时仓库测试业务用例，不依赖生产数据或模型文件。"""

    def setUp(self):
        """为每个测试建立独立持久化目录。"""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = GameRepository(self.temp.name)
        self.service = GameService(self.repo)

    def move(self, game, action, **body):
        """使用当前快照版本提交命令。"""
        return self.service.execute(game['id'], action, {'version': game['version'], **body})

    def test_round_undo_persistence_and_illegal_requests(self):
        """人类与 AI 交替、非法操作不变盘、重启恢复和悔棋。"""
        game = self.service.create('wolf', 'random')
        self.assertEqual(len(game['legal_moves']), 8)
        with self.assertRaises(GameError):
            self.move(game, 'ai')
        with self.assertRaises(GameError):
            self.move(game, 'move', **{'from': 0, 'to': 24})
        first = self.move(game, 'move', **{'from': 2, 'to': 12})
        self.assertEqual(first['counts']['sheep'], 14)
        self.assertTrue(first['needs_ai'])
        with self.assertRaises(GameError):
            self.move(first, 'move', **{'from': 10, 'to': 5})
        second = self.move(first, 'ai')
        self.assertTrue(second['human_turn'])
        recovered = GameService(GameRepository(self.temp.name)).get(game['id'])
        self.assertEqual(second, recovered)
        undone = self.move(second, 'undo')
        self.assertEqual(undone['ply'], 0)
        self.assertEqual(undone['pieces'], game['pieces'])
        self.assertGreater(undone['version'], second['version'])

    def test_concurrent_duplicate_only_one_move(self):
        """重复提交只允许一个请求成功，避免跳过轮次。"""
        game = self.service.create('wolf', 'random')
        def attempt(_):
            """提交同一版本并把冲突转换为可比较结果。"""
            try:
                return self.move(game, 'move', **{'from': 2, 'to': 12})['ply']
            except GameError as error:
                return error.status
        with concurrent.futures.ThreadPoolExecutor(2) as executor:
            self.assertEqual(sorted(executor.map(attempt, range(2))), [1, 409])

    def test_sheep_spectator_and_ai_failure(self):
        """羊方等待 AI；观战仅 AI 落子；推理失败不改变棋盘。"""
        for side in ('sheep', 'spectator'):
            game = self.service.create(side, 'random')
            self.assertTrue(game['needs_ai'])
            reply = self.move(game, 'ai')
            self.assertEqual(reply['human_turn'], side == 'sheep')
        game = self.service.create('sheep', 'nn')
        with patch('backend.service.get_agent', side_effect=FileNotFoundError):
            with self.assertRaises(GameError) as caught:
                self.move(game, 'ai')
            self.assertEqual(caught.exception.status, 503)
        self.assertEqual(self.service.get(game['id']), game)

    def test_archive_matches_training_and_is_idempotent(self):
        """终局只归档一次，保留训练读取的局面与坐标字段。"""
        game = self.service.create('wolf', 'random')
        game = self.move(game, 'move', **{'from': 2, 'to': 12})
        finished = self.move(game, 'finish', result=2)
        self.assertTrue(finished['over'])
        self.repo.export_records()
        lines = (Path(self.temp.name) / 'human_games.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record['result'], 2)
        self.assertEqual(record['resigned'], 'human')
        self.assertEqual(record['moves'][0]['from'], 2)
        self.assertIn('wolves', record['moves'][0])
        with self.assertRaises(GameError):
            self.move(finished, 'finish', result=1)

    def test_rule_terminal_automatic_archive_and_history(self):
        """服务端保存重复规则历史，并自动判断步数终局。"""
        game = self.service.create('wolf', 'random')
        with self.repo.transaction() as db:
            saved = self.repo.load(db, game['id'])
            saved['state']['ply'] = 239
            self.repo.save(db, saved)
        final = self.move(game, 'move', **{'from': 2, 'to': 12})
        self.assertEqual(final['result'], 3)
        self.assertEqual(final['legal_moves'], [])
        with self.repo.transaction() as db:
            self.assertEqual(len(self.repo.load(db, game['id'])['state']['history']), 1)


class HttpTests(unittest.TestCase):
    """通过实际 HTTP 验证路由、协议和联机入口移除。"""

    def setUp(self):
        """为测试启动临时端口和独立数据目录。"""
        self.temp = tempfile.TemporaryDirectory()
        self.server = create_server(port=0, data_dir=self.temp.name)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = 'http://127.0.0.1:' + str(self.server.server_port)

    def tearDown(self):
        """关闭 HTTP 线程并移除临时数据。"""
        self.server.shutdown(); self.server.server_close(); self.thread.join()
        self.temp.cleanup()

    def request(self, path, body=None):
        """发送请求并保留错误状态，用于断言 API 行为。"""
        request = urllib.request.Request(self.base+path, data=None if body is None else body.encode(),
                                         headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as response:
            return response.code, response.read()

    def test_routes_and_payload_validation(self):
        """只开放新对局接口；无效 JSON、路径穿越和旧接口返回明确错误。"""
        status, raw = self.request('/api/games', '{"side":"wolf","agent":"random"}')
        self.assertEqual(status, 200)
        game = json.loads(raw)
        self.assertEqual(self.request('/api/games/'+game['id'])[0], 200)
        for path in ('/api/create_room', '/api/record_game', '/api/move'):
            self.assertEqual(self.request(path, '{}')[0], 404)
        self.assertEqual(self.request('/api/games', '[')[0], 400)
        self.assertEqual(self.request('/api/games', '[]')[0], 400)
        self.assertEqual(self.request('/api/games', '{"side":[]}')[0], 400)
        self.assertEqual(self.request('/api/games', '{"agent":[]}')[0], 400)
        self.assertEqual(self.request('/%2e%2e/server.py')[0], 404)
        self.assertEqual(self.request('/')[0], 200)
        for asset in ('game.js', 'board.js', 'ui.js', 'api.js'):
            self.assertEqual(self.request('/'+asset)[0], 200)


if __name__ == '__main__':
    unittest.main()
