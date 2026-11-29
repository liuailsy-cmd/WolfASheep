"""SQLite 对局仓库：原子保存状态及棋谱，并导出兼容原训练脚本的 JSONL。"""
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .errors import GameError


class GameRepository:
    """持久化边界；业务层无需了解 SQL 或文件格式。"""

    def __init__(self, directory):
        """初始化数据目录和表，不更改已有训练文件。"""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'games.sqlite3'
        self.export_lock = threading.Lock()
        with self.transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS games (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL, exported INTEGER DEFAULT 0)')
        self.export_records()

    @contextmanager
    def transaction(self):
        """用 SQLite 写事务串行化同一版本的落子，失败时整体回滚。"""
        db = sqlite3.connect(self.path, timeout=60)
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def load(self, db, game_id):
        """读取对局，ID 不存在时返回业务层可识别的 404。"""
        row = db.execute('SELECT payload FROM games WHERE id=?', (game_id,)).fetchone()
        if row is None:
            raise GameError('对局不存在，请重新开始', 404)
        return json.loads(row[0])

    def save(self, db, game):
        """原子保存最新棋盘；每个终局只创建一份归档记录。"""
        db.execute('INSERT OR REPLACE INTO games VALUES (?,?)',
                   (game['id'], json.dumps(game, ensure_ascii=False)))
        if game['result'] is not None:
            record = {'game_id': game['id'], 'moves': game['moves'],
                      'result': game['result'], 'human': game['side'] != 'spectator',
                      'manual': game.get('manual', False)}
            if game.get('resigned') is not None:
                record['resigned'] = game['resigned']
            db.execute('INSERT OR IGNORE INTO records(id,payload) VALUES (?,?)',
                       (game['id'], json.dumps(record, ensure_ascii=False)))

    def export_records(self):
        """追加兼容训练格式的终局记录；按 game_id 去重，保留原有 JSONL 数据。"""
        path = self.directory / 'human_games.jsonl'
        with self.export_lock, self.transaction() as db:
            pending = db.execute('SELECT id,payload FROM records WHERE exported=0').fetchall()
            if not pending:
                return
            existing = set()
            if path.exists():
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        try:
                            existing.add(json.loads(line).get('game_id'))
                        except (ValueError, AttributeError):
                            continue
            with path.open('a', encoding='utf-8') as stream:
                for game_id, payload in pending:
                    if game_id not in existing:
                        stream.write(payload + '\n')
                    db.execute('UPDATE records SET exported=1 WHERE id=?', (game_id,))
