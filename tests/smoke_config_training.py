"""用真实模型和临时输出各跑一次配置化SL与RL，生产账本不变。"""
import copy
import tempfile
from pathlib import Path
from unittest.mock import patch
from tools.training_config import ROOT,load_config
from tools.train import prepare,run
from tools.training_lifecycle import TrainingLifecycle


def main():
    """缩小计算量验证阶段连接、配置参数及20局评估输出。"""
    registry=ROOT/'rl/checkpoints/model_registry.json'
    before=registry.read_bytes() if registry.exists() else None
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'lifecycle').mkdir()
        for mode in ('supervised','reinforcement'):
            config=load_config(ROOT/f'configs/{mode}.yaml')
            config['data']['recent_games']=3
            if mode=='supervised':config['training']['epochs']=1
            else:
                config['offline']['epochs']=1
                config['selfplay']['iters']=1;config['selfplay']['steps']=32
            prepared=prepare(config)
            assert prepared[1]['selected_games']==3
            directory=Path(tmp)/mode;directory.mkdir()
            # 评估照常执行，只有生产冠军登记写入被重定向到临时位置。
            from tools.train import save as real_save
            def isolated_save(path,value):
                """保持生产最佳模型指针不变。"""
                real_save(Path(tmp)/'registry.json' if path==registry else path,value)
            with patch('tools.train.save',side_effect=isolated_save):
                manifest=run(config,directory,prepared,lifecycle=TrainingLifecycle(Path(tmp)/"lifecycle"))
            assert manifest['status']=='complete'
            assert manifest['evaluation']['games']==20
            assert (directory/'model.pt').is_file()
            if mode=='reinforcement':
                assert manifest['selfplay_training']['init']==str(directory/'reward_rl.pt')
            print('PASS CONFIG MODE',mode)
    assert (registry.read_bytes() if registry.exists() else None)==before


if __name__=='__main__':main()
