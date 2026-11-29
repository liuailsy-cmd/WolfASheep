"""增量账本和奖励方向回归，不需要模型或生产数据。"""
import tempfile
import unittest
from pathlib import Path
from tools.training_data import TrainingLedger
from tools.reward_rl import discounted_returns


def fixture():
    """提供一个明确标记为测试的合法初局落子。"""
    return {'game_id':'fixture','human':True,'result':1,'moves':[
        {'wolves':14,'sheep':33553408,'turn':0,'from':2,'to':12}]}


class IncrementalTests(unittest.TestCase):
    """确认去重、失败重试及逐步奖励视角。"""
    def test_commit_rollback_and_duplicate(self):
        """成功才消费；失败回滚；同ID和语义重复均不能重复消费。"""
        with tempfile.TemporaryDirectory() as tmp:
            ledger=TrainingLedger(tmp);game=fixture()
            self.assertEqual(len(ledger.pending([game,game])),1)
            ledger.consume([game],'failed');ledger.close(False)
            ledger=TrainingLedger(tmp)
            self.assertEqual(len(ledger.pending([game])),1)
            ledger.consume([game],'success');ledger.close(True)
            ledger=TrainingLedger(tmp)
            self.assertEqual(ledger.pending([game]),[])
            copy={**game,'game_id':'another-id'}
            self.assertEqual(ledger.pending([copy]),[])
            ledger.close(True)

    def test_rewards(self):
        """狼胜时狼正奖励、羊负奖励，和棋为零，按步距折扣。"""
        game=fixture();game['moves']=[{'turn':0},{'turn':1}]
        self.assertEqual(discounted_returns(game),[.99,-1.])
        game['result']=3
        self.assertEqual(discounted_returns(game),[0.,0.])

    def test_reset_prevents_legacy_reimport(self):
        """清除标记后，旧成功版本的快照不能再次把数据标记为已使用。"""
        import json
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'human.jsonl'
            old=Path(tmp)/'old';old.mkdir()
            (old/'manifest.json').write_text(json.dumps({'status':'complete',
                'arguments':{'human_games':str(source)}}))
            (old/'human_games.snapshot.jsonl').write_text(json.dumps(fixture())+'\n')
            ledger=TrainingLedger(tmp);ledger.migrate(source)
            self.assertEqual(ledger.pending([fixture()]),[])
            self.assertTrue(ledger.reset_usage(source))
            ledger.close(True)
            ledger=TrainingLedger(tmp);ledger.migrate(source)
            self.assertEqual(len(ledger.pending([fixture()])),1)
            ledger.close(True)


if __name__=='__main__':
    unittest.main()
