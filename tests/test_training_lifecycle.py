"""初始化生命周期回归：成功仅一次、失败可重试、历史模型可识别。"""
import json
import tempfile
import unittest
from pathlib import Path
from tools.training_lifecycle import TrainingLifecycle
from tools.training_utils import save


class LifecycleTests(unittest.TestCase):
    """监督与持续强化的阶段隔离。"""
    def test_once_then_reinforcement(self):
        """初始化前允许监督，成功后拒绝监督但允许RL。"""
        with tempfile.TemporaryDirectory() as tmp:
            lifecycle=TrainingLifecycle(tmp)
            lifecycle.check('supervised')
            lifecycle.check('supervised')  # 未成功不写标记，失败后可重试
            lifecycle.complete('supervised','model.pt','run',save)
            with self.assertRaises(ValueError):lifecycle.check('supervised')
            lifecycle.check('reinforcement')

    def test_historical_supervised(self):
        """已有历史SL模型时不要求重新初始化。"""
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'versions/old';run.mkdir(parents=True)
            save(run/'manifest.json',{'status':'complete','training':{'epochs':5}})
            lifecycle=TrainingLifecycle(tmp)
            with self.assertRaises(ValueError):lifecycle.check('supervised')
            lifecycle.check('reinforcement')


if __name__=='__main__':unittest.main()
