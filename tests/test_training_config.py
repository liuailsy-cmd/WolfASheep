"""YAML参数、最近N局、路径及两种训练模式的回归。"""
import copy
import tempfile
import unittest
from pathlib import Path
from tools.training_config import ROOT,load_config,select_recent,validate


def game(index):
    """构造各不相同的内容，用于验证筛选而非棋规。"""
    return {'game_id':str(index),'result':1,'moves':[{
        'wolves':14,'sheep':33553408,'turn':0,'from':index,'to':12}]}


class ConfigTests(unittest.TestCase):
    """只测试配置和选择，不依赖训练或生产账本。"""
    def test_both_configs_and_recent_default(self):
        """两份配置必须完整有效，且默认最近1000局及best模型。"""
        for name in ('supervised','reinforcement'):
            config=load_config(ROOT/f'configs/{name}.yaml')
            self.assertEqual(config['mode'],name)
            self.assertEqual(config['data']['recent_games'],1000)
            self.assertEqual(config['base_model'],'best')

    def test_latest_n_and_duplicates(self):
        """按追加顺序保留最近N条唯一对局，不受账本影响。"""
        rows=[game(i) for i in range(5)]
        self.assertEqual([g['game_id'] for g in select_recent(rows,2)],['3','4'])
        self.assertEqual(len(select_recent(rows,1000)),5)
        duplicate=copy.deepcopy(rows[0]);duplicate['game_id']='copy'
        selected=select_recent(rows+[duplicate],5)
        self.assertEqual(selected[-1]['game_id'],'copy')
        self.assertNotIn('0',[g['game_id'] for g in selected])

    def test_reject_invalid_values_and_typo(self):
        """无效数值及参数拼写错误不可静默忽略。"""
        base=load_config(ROOT/'configs/reinforcement.yaml')
        for path,value in [(('data','recent_games'),0),(('offline','lr'),-1),
                           (('selfplay','gamma'),2),(('evaluation','games'),10),
                           (('offline','typo'),1)]:
            config=copy.deepcopy(base);config[path[0]][path[1]]=value
            with self.assertRaises(ValueError):validate(config)

    def test_best_resolution_prefers_registered_champion(self):
        """登记冠军优先于最新候选，显式路径始终可独立指定。"""
        import json
        from unittest.mock import patch
        from tools.training_config import resolve_base
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);checkpoints=root/'rl/checkpoints';checkpoints.mkdir(parents=True)
            champion=checkpoints/'champion.pt';champion.touch()
            explicit=checkpoints/'explicit.pt';explicit.touch()
            (checkpoints/'model_registry.json').write_text(json.dumps({'best_model':str(champion)}))
            with patch('tools.training_config.ROOT',root):
                self.assertEqual(resolve_base('best'),(champion,'registry'))
                self.assertEqual(resolve_base(str(explicit)),(explicit,'explicit'))


if __name__=='__main__':
    unittest.main()
