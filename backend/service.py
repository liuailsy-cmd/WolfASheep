"""人机对局用例：所有规则、轮次、AI 调用、悔棋与输出快照均由此负责。"""
import logging
import secrets

from ai.protocol import GameState, legal_moves, terminal_outcome, TURN_JSON
from ai.rules import WOLF, SHEEP, popcount
from ai.agents import AGENTS, get_agent
from .errors import GameError


class GameService:
    """只依赖规则、原智能体接口及仓库，不依赖 HTTP 或前端。"""

    def __init__(self, repository):
        """注入仓库，便于测试和更换存储实现。"""
        self.repository = repository

    def create(self, side='wolf', agent='nn'):
        """创建标准初局，不在创建时隐式执行 AI。"""
        if (side not in ('wolf', 'sheep', 'spectator') or
                not isinstance(agent, str) or agent not in AGENTS):
            raise GameError('阵营或智能体无效')
        game = {'id': secrets.token_urlsafe(24), 'side': side, 'agent': agent,
                'state': GameState().to_json(), 'moves': [], 'undo': [],
                'version': 0, 'result': None}
        with self.repository.transaction() as db:
            self.repository.save(db, game)
        return self.snapshot(game)

    def get(self, game_id):
        """从持久化仓库恢复服务端权威局面。"""
        with self.repository.transaction() as db:
            return self.snapshot(self.repository.load(db, game_id))

    def execute(self, game_id, action, body):
        """在同一个事务内校验版本并执行一条命令，禁止重复和过期请求。"""
        with self.repository.transaction() as db:
            game = self.repository.load(db, game_id)
            if type(body.get('version')) is not int or body['version'] != game['version']:
                raise GameError('棋盘已更新，请同步后再操作', 409)
            if game['result'] is not None:
                raise GameError('对局已结束，请重新开始', 409)
            if action in ('move', 'ai'):
                self.move(game, body, action == 'ai')
            elif action == 'undo':
                self.undo(game)
            elif action == 'finish':
                if type(body.get('result')) is not int or body['result'] not in (1, 2, 3):
                    raise GameError('请选择有效结果')
                game['result'], game['manual'] = body['result'], True
                if body['result'] != 3:
                    loser = 'sheep' if body['result'] == 1 else 'wolf'
                    game['resigned'] = (None if game['side'] == 'spectator' else
                                        'human' if loser == game['side'] else 'ai')
            else:
                raise GameError('接口不存在', 404)
            game['version'] += 1
            self.repository.save(db, game)
        # 归档以 SQLite 为准；导出失败不撤销已经提交的合法落子。
        try:
            self.repository.export_records()
        except OSError:
            logging.exception('对局已保存到 SQLite，训练 JSONL 导出将在下次操作或启动时重试')
        return self.snapshot(game)

    def human_turn(self, game, state):
        """根据服务端保存的阵营决定当前是否允许人类落子。"""
        return (game['side'] == 'wolf' and state.turn == WOLF or
                game['side'] == 'sheep' and state.turn == SHEEP)

    def move(self, game, body, ai):
        """调用原 AI 或匹配人类目标，使用同一规则入口校验并应用走子。"""
        state = GameState.from_json(game['state'])
        if ai == self.human_turn(game, state):
            raise GameError('当前不是该操作者的轮次', 409)
        legal = legal_moves(state)
        if ai:
            agent = body.get('agent', game['agent'])
            if not isinstance(agent, str) or agent not in AGENTS:
                raise GameError('未知智能体')
            try:
                move = get_agent(agent).choose_move(state)
            except Exception as exc:
                raise GameError('AI 暂不可用，请检查模型或选择随机智能体', 503) from exc
            game['agent'] = agent
        else:
            frm, to = body.get('from'), body.get('to')
            if type(frm) is not int or type(to) is not int:
                raise GameError('落子坐标必须为整数')
            move = next((m for m in legal if m.frm == frm and m.to == to), None)
        if move is None or move not in legal:
            raise GameError('非法走法')
        game['undo'].append(game['state'])
        game['moves'].append({'wolves': state.wolves, 'sheep': state.sheep,
                              'turn': state.turn, **move.to_json(), 'name': move.name,
                              'source': 'ai' if ai else 'human'})
        next_state = state.after(move)
        game['state'] = next_state.to_json()
        _, game['result'] = terminal_outcome(next_state)

    def undo(self, game):
        """撤销到人类上一轮；观战撤两手，无历史时拒绝。"""
        if not game['undo']:
            raise GameError('没有可以撤销的走子')
        count = 2 if (game['side'] == 'spectator' or
                      self.human_turn(game, GameState.from_json(game['state']))) else 1
        for _ in range(min(count, len(game['undo']))):
            game['state'] = game['undo'].pop()
            game['moves'].pop()

    def snapshot(self, game):
        """只输出渲染所需数据，前端无需计算棋规、存活数或胜负。"""
        state = GameState.from_json(game['state'])
        over = game['result'] is not None
        human_turn = not over and self.human_turn(game, state)
        legal = [] if over else legal_moves(state)
        return {'id': game['id'], 'version': game['version'], 'side': game['side'],
                'agent': game['agent'], 'turn': TURN_JSON[state.turn], 'ply': state.ply,
                'over': over, 'result': game['result'], 'human_turn': human_turn,
                'needs_ai': not over and not human_turn,
                'can_undo': bool(game['undo']) and not over,
                'counts': {'wolf': popcount(state.wolves), 'sheep': popcount(state.sheep)},
                'pieces': [{'position': p, 'side': side} for side, mask in
                           (('W', state.wolves), ('S', state.sheep))
                           for p in range(25) if mask & (1 << p)],
                'legal_moves': [m.to_json() for m in legal], 'moves': game['moves']}
