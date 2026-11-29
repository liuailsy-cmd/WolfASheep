"""比较部署模型、best 检查点和已有成功版本，保存循环赛选优结果。"""
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone, timedelta

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')


def main():
    """候选逐对交替阵营对弈20局，按胜加半和累计分选优；同分优先部署模型。"""
    import torch
    from rl.eval import load_model,net_move_fn,play_match
    from rl.common import seed_all
    torch.set_num_threads(1)
    paths=[ROOT/'rl/checkpoints/model.pt',ROOT/'rl/checkpoints/best.pt']
    for manifest_path in sorted((ROOT/'rl/checkpoints/versions').glob('*/manifest.json')):
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('status')=='complete' and (manifest_path.parent/'model.pt').exists():
            paths.append(manifest_path.parent/'model.pt')
    candidates=[];seen=set()
    for path in paths:
        payload=torch.load(path,map_location='cpu');state=payload.get('state_dict',payload)
        digest=hashlib.sha256()
        for key,tensor in sorted(state.items()):
            digest.update(key.encode());digest.update(tensor.cpu().contiguous().numpy().tobytes())
        fingerprint=digest.hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        options=payload.get('args',{})
        net=load_model(str(path),'cpu',int(payload.get('filters',options.get('filters',64))),
                       int(payload.get('layers',options.get('layers',12))))
        candidates.append({'path':str(path),'weights_sha256':fingerprint,'net':net,'score':0.})
    matches=[]
    for i,first in enumerate(candidates):
        for j in range(i+1,len(candidates)):
            second=candidates[j];seed_all(20261129)
            result=play_match(net_move_fn(first['net'],'cpu'),net_move_fn(second['net'],'cpu'),20,20261129)
            first['score']+=result['win']+result['draw']*.5
            second['score']+=result['loss']+result['draw']*.5
            match={'first':i,'second':j,'games':20,'first_result':result}
            matches.append(match);print('MATCH',json.dumps(match),flush=True)
    winner=max(candidates,key=lambda candidate:candidate['score'])
    output=ROOT/'rl/checkpoints/model_selection'/datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True)
    report={'winner':winner['path'],'candidates':[{k:v for k,v in c.items() if k!='net'} for c in candidates],
            'matches':matches,'tie_break':'prefer earlier candidate; deployed model first',
            'limitation':'standard initial board and categorical sampling at temperature 1; 20 games have sampling variance'}
    (output/'selection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('WINNER',winner['path'],flush=True)
    print('REPORT',output/'selection.json',flush=True)
    # 用选出的模型运行全部原有数据，训练脚本根据YAML选择最近N局，不依赖消费标记。
    import subprocess
    subprocess.run([sys.executable,'-u',str(ROOT/'tools/train.py'),
                    '--config','configs/reinforcement.yaml','--base-model',winner['path']],check=True,cwd=ROOT)


if __name__=='__main__':
    main()
