"""配置化训练：选定base模型和最近N局；支持SL及离线RL→自对弈两种模式。"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from uuid import uuid4

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
from tools.training_config import load_config,project_path,select_recent,resolve_base
from tools.training_lifecycle import TrainingLifecycle
from tools.training_utils import audit,save,Tee,stage_log


def prepare(config):
    """冻结本次选定数据与base；不访问旧数据消费账本。"""
    path=project_path(config['data']['path']);raw=path.read_bytes()
    valid,stats=audit(raw)
    selected=select_recent(valid,config['data']['recent_games'])
    if not selected: raise ValueError('配置的数据源中没有有效对局')
    base,reason=resolve_base(config['base_model'])
    stats.update(selected_games=len(selected),selected_moves=sum(len(g['moves']) for g in selected),
                 recent_games_limit=config['data']['recent_games'],source_sha256=hashlib.sha256(raw).hexdigest(),
                 ordering='JSONL append order, latest valid unique games',consumption_filter=False)
    return selected,stats,base,reason


def evaluate(directory,base_model,config,filters,layers):
    """固定20局，多项分布采样，保存新旧阵营、种子与逐局走子。"""
    from rl.eval import load_model,net_move_fn,play_match
    temperature=config['evaluation']['temperature'];seed=config['runtime']['seed']
    old=load_model(str(base_model),'cpu',filters,layers)
    new=load_model(str(directory/'model.pt'),'cpu',filters,layers)
    with stage_log(directory/'evaluation.log'):
        result=play_match(net_move_fn(new,'cpu',temperature),net_move_fn(old,'cpu',temperature),20,seed,
                          trace_path=directory/'evaluation_games.jsonl')
        rows=[json.loads(x) for x in (directory/'evaluation_games.jsonl').read_text().splitlines()]
        report={'games':20,'new_model_wolf_games':10,'new_model_sheep_games':10,'new_vs_old':result,
                'score_rate':(result['win']+result['draw']*.5)/20,'temperature':temperature,
                'seed':seed,'sampling':'multinomial','unique_trajectories':len({json.dumps(r['moves']) for r in rows})}
        save(directory/'evaluation.json',report);print('EVALUATION',report,flush=True)
    return report


def run(config,directory,prepared,lifecycle=None):
    """执行选择的模式，阶段间显式传递检查点并保留全部配置与产物。"""
    lifecycle=lifecycle or TrainingLifecycle(ROOT/'rl/checkpoints')
    lifecycle.check(config['mode'])
    import numpy as np
    import torch
    from rl.export import export
    torch.set_num_threads(config['runtime']['threads'])
    games,stats,base,reason=prepared
    init=directory/'init.pt';shutil.copy2(base,init)
    payload=torch.load(init,map_location='cpu');old_options=payload.get('args',{})
    filters=int(payload.get('filters',old_options.get('filters',64)))
    layers=int(payload.get('layers',old_options.get('layers',12)))
    manifest={'status':'running','mode':config['mode'],'base_model':str(base),'base_resolution':reason,
              'config':config,'data':stats,'init_sha256':hashlib.sha256(init.read_bytes()).hexdigest(),
              'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__}}
    save(directory/'manifest.json',manifest);save(directory/'data_stats.json',stats)
    (directory/'human_games.snapshot.jsonl').write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in games),encoding='utf-8')
    try:
        if config['mode']=='supervised':
            from rl.online_train import games_to_samples
            from rl.sl_train import train
            arrays=games_to_samples(games)
            opts=copy.deepcopy(config['training']);n=len(arrays[3]);n_val=int(n*opts['val_frac'])
            if not 0<n_val<n: raise ValueError('监督学习样本不足以划分验证集，请调整数据或val_frac')
            np.savez_compressed(directory/'train.npz',**dict(zip(('X','pi','mask','v'),arrays)))
            opts['batch']=min(opts['batch'],n-n_val)
            options=argparse.Namespace(**opts,data=str(directory/'train.npz'),out_dir=str(directory),
                        init=str(init),filters=filters,layers=layers,seed=config['runtime']['seed'],no_tb=False)
            manifest.update(stage='supervised',effective_training=vars(options));save(directory/'manifest.json',manifest)
            with stage_log(directory/'supervised.log'):
                train(options)
                export(str(directory/'sl_policy.pt'),str(directory/'model.pt'),filters,layers)
        else:
            from tools.reward_rl import train as reward_train
            from rl.selfplay_train import train as selfplay_train
            manifest['stage']='offline_rl';save(directory/'manifest.json',manifest)
            with stage_log(directory/'offline_rl.log'):
                reward_train(games,init,directory,seed=config['runtime']['seed'],**config['offline'])
            sp_dir=directory/'selfplay';options=argparse.Namespace(**config['selfplay'],
                init=str(directory/'reward_rl.pt'),baseline=str(directory/'reward_rl.pt'),out_dir=str(sp_dir),
                filters=filters,layers=layers,eval_every=config['selfplay']['iters']+1,eval_games=20,
                promote_threshold=.52,seed=config['runtime']['seed'],no_tb=False)
            manifest.update(stage='selfplay',selfplay_training=vars(options));save(directory/'manifest.json',manifest)
            with stage_log(directory/'selfplay.log'):
                selfplay_train(options)
                export(str(sp_dir/'final.pt'),str(directory/'model.pt'),filters,layers)
        manifest['stage']='evaluation';save(directory/'manifest.json',manifest)
        result=evaluate(directory,init,config,filters,layers)
        # 只有直接击败已记录冠军才能晋升；打败任意手动指定弱模型不等于最佳。
        champion,_=resolve_base('best')
        promoted=base.resolve()==champion.resolve() and result['score_rate']>.5
        best_path=directory/'model.pt' if promoted else champion
        save(ROOT/'rl/checkpoints/model_registry.json',{'best_model':str(best_path.resolve()),
             'promotion_rule':'score > 0.5 in 20 games against recorded champion',
             'last_run':str(directory),'last_run_promoted':promoted})
        lifecycle.complete(config['mode'],directory/'model.pt' if config['mode']=='supervised' else base,directory,save)
        manifest.update(status='complete',stage='complete',evaluation=result,promoted=promoted,
                        model_sha256=hashlib.sha256((directory/'model.pt').read_bytes()).hexdigest())
    except Exception:
        manifest['status']='failed';raise
    finally:
        save(directory/'manifest.json',manifest)
    print('COMPLETE',directory,flush=True)
    return manifest


def main():
    """读取YAML，支持只查看计划；运行时用独立锁和版本目录保存完整日志。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/reinforcement.yaml')
    parser.add_argument('--base-model',help='覆盖YAML的base_model')
    parser.add_argument('--data',help='覆盖YAML数据文件路径')
    parser.add_argument('--recent-games',type=int,help='覆盖最近对局数量')
    parser.add_argument('--dry-run',action='store_true',help='仅校验和显示数据、基础模型计划，不训练')
    args=parser.parse_args();config=load_config(project_path(args.config))
    if args.base_model is not None: config['base_model']=args.base_model
    if args.data is not None: config['data']['path']=args.data
    if args.recent_games is not None: config['data']['recent_games']=args.recent_games
    from tools.training_config import validate
    validate(config)
    lifecycle=TrainingLifecycle(ROOT/'rl/checkpoints')
    lifecycle.check(config['mode'])
    output=project_path(config['output_dir'])
    prepared=prepare(config)
    plan={'config':config,'data':prepared[1],'base_model':str(prepared[2]),'base_resolution':prepared[3]}
    if args.dry_run:
        print(json.dumps(plan,ensure_ascii=False,indent=2));return
    output.mkdir(parents=True,exist_ok=True)
    (ROOT/'rl/checkpoints').mkdir(parents=True,exist_ok=True)
    lock=sqlite3.connect(ROOT/'rl/checkpoints/training_jobs.sqlite3',timeout=1)
    lock.execute('CREATE TABLE IF NOT EXISTS lock_state (id INTEGER)');lock.commit()
    lock.execute('BEGIN IMMEDIATE')
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    directory=output/(config['mode']+'_'+stamp+'_'+uuid4().hex[:6]);directory.mkdir()
    import yaml
    (directory/'config.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    save(directory/'plan.json',plan)
    started=time.time()
    try:
        with (directory/'train.log').open('w',encoding='utf-8') as log:
            stdout,stderr=sys.stdout,sys.stderr
            sys.stdout,sys.stderr=Tee(stdout,log),Tee(stderr,log)
            try:
                print('PLAN',json.dumps(plan,ensure_ascii=False),flush=True)
                manifest=run(config,directory,prepared)
                manifest['elapsed_seconds']=time.time()-started;save(directory/'manifest.json',manifest)
            except Exception:
                traceback.print_exc();raise
            finally:
                sys.stdout,sys.stderr=stdout,stderr
    finally:
        lock.rollback();lock.close()


if __name__=='__main__':
    main()
