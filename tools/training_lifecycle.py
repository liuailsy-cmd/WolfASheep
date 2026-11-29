"""训练生命周期：监督仅用于初始化，已有预训练模型后进入强化阶段。"""
import json
from pathlib import Path


class TrainingLifecycle:
    """识别已完成的初始化，兼容历史监督模型，不以每次服务启动为初始化。"""
    def __init__(self, checkpoints):
        """注入模型目录，便于隔离测试。"""
        self.checkpoints=Path(checkpoints)
        self.path=self.checkpoints/'training_lifecycle.json'

    def status(self):
        """优先读取显式状态，再识别历史已成功的SL训练记录。"""
        if self.path.exists():
            return json.loads(self.path.read_text(encoding='utf-8'))
        for file in sorted((self.checkpoints/'versions').glob('*/manifest.json')):
            manifest=json.loads(file.read_text(encoding='utf-8'))
            if manifest.get('status')!='complete':continue
            if manifest.get('mode')=='supervised' or manifest.get('training'):
                return {'initialized':True,'origin':'historical_supervised',
                        'model':str(file.parent/'model.pt'),'run':str(file.parent)}
        return {'initialized':False}

    def check(self, mode):
        """监督初始化只允许一次；失败的初始化没有完成标记，可以重试。"""
        if mode=='supervised' and self.status().get('initialized'):
            raise ValueError('监督初始化阶段已完成，后续请使用 configs/reinforcement.yaml；重启服务不会重新执行监督学习')

    def complete(self, mode, model, run, save):
        """成功初始化或成功导入已有基础模型后，原子记录强化阶段状态。"""
        if not self.path.exists():
            previous=self.status()
            save(self.path,{'initialized':True,'next_stage':'reinforcement',
                'origin':previous.get('origin','supervised' if mode=='supervised' else 'imported_base_model'),
                'model':previous.get('model',str(model)), 'run':previous.get('run',str(run))})
