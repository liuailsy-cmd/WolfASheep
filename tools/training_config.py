"""YAML配置、最近N局选择和最佳基础模型解析；不导入训练依赖。"""
import copy
import json
import math
from pathlib import Path
from tools.training_data import keys

ROOT=Path(__file__).resolve().parent.parent


def project_path(value):
    """所有相对路径统一相对项目根目录，避免工作目录影响配置。"""
    path=Path(value)
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def validate(config):
    """严格校验配置结构、未知字段和数值范围，防止拼写错误静默失效。"""
    schema={
        'data':{'path','recent_games'},'runtime':{'seed','threads'},
        'evaluation':{'games','temperature'},
        'training':{'epochs','batch','lr','val_frac','wd','lambda_v'},
        'offline':{'epochs','batch','lr','gamma','temperature','weight_max','kl_coef','value_coef','wd','grad_clip'},
        'selfplay':{'iters','steps','minibatch','epochs','lr','gamma','lam','eps','c1','c2','kl_coef'}}
    if not isinstance(config,dict) or config.get('mode') not in ('supervised','reinforcement'):
        raise ValueError('mode必须为supervised或reinforcement')
    stages={'training'} if config['mode']=='supervised' else {'offline','selfplay'}
    allowed={'mode','base_model','output_dir','data','runtime','evaluation'}|stages
    if set(config)!=allowed:
        raise ValueError('配置缺失或包含未知字段: '+str(set(config)^allowed))
    for section,fields in schema.items():
        if section not in config: continue
        values=config[section]
        if not isinstance(values,dict) or set(values)!=fields:
            raise ValueError(section+'的字段不完整或包含未知字段')
        for name,value in values.items():
            if name=='path': continue
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(section+'.'+name+'必须是有限数字')
            if name in ('epochs','batch','iters','steps','minibatch','recent_games','threads'):
                if type(value) is not int or value<=0: raise ValueError(name+'必须为正整数')
            elif name=='seed':
                if type(value) is not int or value<0: raise ValueError('seed必须为非负整数')
            elif value<0: raise ValueError(name+'不能为负')
            if name in ('lr','temperature','grad_clip','weight_max') and value<=0:
                raise ValueError(name+'必须大于零')
            if name in ('gamma','lam') and not 0<=value<=1:
                raise ValueError(name+'必须在0到1之间')
            if name=='val_frac' and not 0<value<1:
                raise ValueError('val_frac必须在0到1之间')
            if name=='eps' and not 0<value<1:
                raise ValueError('eps必须在0到1之间')
    if config['evaluation']['games']!=20: raise ValueError('评估固定为20局')
    for value in (config['base_model'],config['output_dir'],config['data']['path']):
        if not isinstance(value,str) or not value.strip(): raise ValueError('模型和数据路径必须是非空字符串')
    return config


def load_config(path):
    """安全读取YAML，不执行任意对象构造。"""
    import yaml
    return validate(yaml.safe_load(Path(path).read_text(encoding='utf-8-sig')))


def select_recent(games,limit):
    """保留同一ID/内容的最新版本，再按文件顺序取最近N局，不查询消费账本。"""
    seen=set();selected=[]
    for game in reversed(games):
        identifiers=keys(game)
        if any(key in seen for key in identifiers): continue
        seen.update(identifiers);selected.append(game)
        if len(selected)==limit: break
    return list(reversed(selected))


def resolve_base(value):
    """best取已登记冠军，首次取最新候选循环赛冠军，再回退best.pt或部署模型。"""
    if value!='best':
        path=project_path(value)
        if not path.is_file(): raise FileNotFoundError(path)
        return path,'explicit'
    registry=ROOT/'rl/checkpoints/model_registry.json'
    if registry.exists():
        path=project_path(json.loads(registry.read_text(encoding='utf-8'))['best_model'])
        if path.is_file(): return path,'registry'
    for report in sorted((ROOT/'rl/checkpoints/model_selection').glob('*/selection.json'),reverse=True):
        path=project_path(json.loads(report.read_text(encoding='utf-8'))['winner'])
        if path.is_file(): return path,'tournament:'+str(report)
    for path in (ROOT/'rl/checkpoints/best.pt',ROOT/'rl/checkpoints/model.pt'):
        if path.is_file(): return path,'fallback'
    raise FileNotFoundError('未找到可用基础模型，请配置base_model')
