"""增量训练账本：按身份及内容指纹去重，并用事务锁防止两次训练并发消费数据。"""
import hashlib
import json
import sqlite3
from pathlib import Path


def keys(game):
    """忽略显示字段，生成稳定的对局 ID 和语义内容指纹。"""
    content = {'result': game['result'], 'moves': [
        {k:m[k] for k in ('wolves','sheep','turn','from','to')} for m in game['moves']]}
    digest = hashlib.sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return ['sha:'+digest] + (['id:'+str(game['game_id'])] if game.get('game_id') else [])


class TrainingLedger:
    """一次成功完整训练才确认新增记录；异常退出时自动回滚消费标记。"""
    def __init__(self, versions):
        """建立全程持有的训练事务，并迁移旧成功训练的数据快照。"""
        self.versions=Path(versions)
        self.versions.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.versions/'training_state.sqlite3',timeout=1)
        self.db.execute('CREATE TABLE IF NOT EXISTS consumed (key TEXT PRIMARY KEY, version TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)')
        self.db.commit()
        self.db.execute('BEGIN IMMEDIATE')

    def migrate(self, source):
        """旧成功版本已接触过的数据不再作为新数据；只迁移相同来源。"""
        marker='migration_done:'+str(Path(source).resolve())
        if self.db.execute('SELECT value FROM meta WHERE key=?',(marker,)).fetchone():
            return
        for path in self.versions.glob('*/manifest.json'):
            manifest=json.loads(path.read_text(encoding='utf-8'))
            old_source=manifest.get('arguments',{}).get('human_games','')
            if manifest.get('status')!='complete' or Path(old_source).resolve()!=Path(source).resolve():
                continue
            snapshot=path.parent/'human_games.snapshot.jsonl'
            if not snapshot.exists():
                continue
            for line in snapshot.read_text(encoding='utf-8-sig').splitlines():
                try:
                    self.consume([json.loads(line)],path.parent.name)
                except (ValueError,KeyError,TypeError):
                    continue
        self.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(marker,'1'))

    def reset_usage(self, source):
        """显式清除已消费标记，并阻止旧快照自动恢复标记；返回备份供审计。"""
        backup=[{'key':key,'version':version} for key,version in
                self.db.execute('SELECT key,version FROM consumed')]
        self.db.execute('DELETE FROM consumed')
        marker='migration_done:'+str(Path(source).resolve())
        self.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',(marker,'1'))
        return backup

    def pending(self, games):
        """返回未被成功训练消费的唯一对局，不修改消费状态。"""
        seen={row[0] for row in self.db.execute('SELECT key FROM consumed')}
        result=[]
        for game in games:
            identifiers=keys(game)
            if any(k in seen for k in identifiers):
                continue
            result.append(game); seen.update(identifiers)
        return result

    def consume(self, games, version):
        """仅在全部阶段成功后调用，记录所用对局。"""
        self.db.executemany('INSERT OR IGNORE INTO consumed VALUES (?,?)',
                            [(key,version) for game in games for key in keys(game)])

    def latest(self):
        """读取上一轮成功的增量训练模型，用作下一轮旧模型。"""
        row=self.db.execute("SELECT value FROM meta WHERE key='latest_model'").fetchone()
        return row[0] if row else None

    def finish(self, model):
        """成功完成评估后推进模型游标。"""
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('latest_model',?)",(str(model),))

    def close(self, success):
        """成功提交；任何失败均回滚，允许下次重试同一批新数据。"""
        try:
            self.db.commit() if success else self.db.rollback()
        finally:
            self.db.close()
