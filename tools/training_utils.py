"""训练公共工具：数据审计、JSON产物及总日志/阶段日志；不选择训练模式。"""
import json
import sys
from pathlib import Path
from contextlib import contextmanager

class Tee:
    """同时写终端与版本日志，避免训练失败后丢失过程信息。"""
    def __init__(self, terminal, log):
        """注入输出目标。"""
        self.terminal, self.log = terminal, log

    def write(self, text):
        """同步写入主要日志。"""
        self.terminal.write(text); self.log.write(text); self.flush()

    def flush(self):
        """及时落盘。"""
        self.terminal.flush(); self.log.flush()


@contextmanager
def stage_log(path):
    """保存阶段独立日志，同时保留总日志与终端输出。"""
    stdout, stderr = sys.stdout, sys.stderr
    with path.open('w', encoding='utf-8') as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            yield
        finally:
            sys.stdout, sys.stderr = stdout, stderr


def save(path, value):
    """原子替换JSON产物，避免中断写入损坏最佳模型登记或版本清单。"""
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def audit(raw):
    """统计并校验每条记录的落子合法性；排除格式错误、非人类记录及空局。"""
    from ai.protocol import GameState, legal_moves
    from collections import Counter
    games, excluded, sources = [], [], Counter()
    total = moves = 0
    for line_no, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        total += 1
        try:
            game = json.loads(line)
            if game.get('human') is not True or game.get('result') not in (1, 2, 3) or not game.get('moves'):
                raise ValueError('非人类对局、无有效结果或空局')
            for move in game['moves']:
                state = GameState(int(move['wolves']), int(move['sheep']), int(move['turn']))
                if not any(m.frm == move['from'] and m.to == move['to'] for m in legal_moves(state)):
                    raise ValueError('包含非法落子')
            games.append(game)
            moves += len(game['moves'])
            sources.update(m.get('source', 'legacy_unknown') for m in game['moves'])
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            excluded.append({'line': line_no, 'reason': str(error)})
    return games, {'raw_records': total, 'valid_games': len(games), 'valid_moves': moves,
                   'move_sources': dict(sources), 'excluded': excluded,
                   'results': dict(Counter(str(g['result']) for g in games))}


