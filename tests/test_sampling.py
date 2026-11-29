"""概率采样回归：非法动作概率为零、按概率采样、可复现和推理一致性。"""
import inspect
import tempfile
import unittest
from pathlib import Path
import torch
from ai.protocol import GameState, legal_moves
from ai.agents.nn_agent import NNNetAgent
from rl.model import policy_probs, sample_action
from rl.eval import net_move_fn, play_match


class UniformNet(torch.nn.Module):
    """用均匀策略隔离采样逻辑，避免真实模型过尖导致统计测试不稳定。"""
    def forward(self, x):
        """返回全零 logits 和零价值。"""
        return torch.zeros((len(x),25,25)),torch.zeros(len(x))


class SamplingTests(unittest.TestCase):
    """测试实际多项分布采样，而非仅检查函数是否被调用。"""
    def test_distribution_and_mask(self):
        """两合法动作应约按3:1采样，其他动作绝不出现。"""
        torch.manual_seed(9)
        logits=torch.zeros((1,25,25));logits[0,0,1]=torch.log(torch.tensor(3.))
        mask=torch.zeros((1,625),dtype=torch.bool);mask[0,1:3]=True
        probs=policy_probs(logits,mask)
        actions=sample_action(probs.expand(10000,-1))
        self.assertTrue(set(actions.tolist()) <= {1,2})
        self.assertTrue(.72 < float((actions==1).float().mean()) < .78)
        self.assertEqual(float(probs[0,0]),0.)
        for temperature in (0,-1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                policy_probs(logits,mask,temperature)

    def test_inference_samples_multiple_legal_moves(self):
        """默认推理温度为1，统一策略会产生多种合法走法。"""
        self.assertEqual(inspect.signature(NNNetAgent).parameters['temperature'].default,1.)
        torch.manual_seed(2);state=GameState();fn=net_move_fn(UniformNet(),'cpu')
        moves=[fn(state) for _ in range(64)]
        self.assertGreater(len(set(moves)),1)
        self.assertTrue(all(move in legal_moves(state) for move in moves))

    def test_match_reproducibility_and_traces(self):
        """每局种子不同，同种子重跑可复现并保存逐局棋谱。"""
        fn=net_move_fn(UniformNet(),'cpu')
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a.jsonl',Path(tmp)/'b.jsonl'
            self.assertEqual(play_match(fn,fn,4,seed=7,trace_path=a),
                             play_match(fn,fn,4,seed=7,trace_path=b))
            self.assertEqual(a.read_text(),b.read_text())
            import json
            rows=[json.loads(x) for x in a.read_text().splitlines()]
            self.assertEqual([r['seed'] for r in rows],[7,8,9,10])
            self.assertEqual([r['model_side'] for r in rows],['W','S','W','S'])
            self.assertNotEqual(rows[0]['moves'],rows[1]['moves'])


if __name__=='__main__':
    unittest.main()
