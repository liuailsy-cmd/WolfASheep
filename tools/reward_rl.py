"""新增对局离线 RL：终局奖励估计回报，以优势加权策略更新和价值回归微调。

采用 AWR 思路，不把缺少行为概率的历史动作冒充 PPO 在线采样；网络和推理不变。
参考 https://arxiv.org/abs/1910.00177
"""
import math


def discounted_returns(game, gamma=0.99):
    """从每步行棋方视角计算终局回报：胜 +1、负 -1、和 0，再按距离折扣。"""
    winner=0 if game['result']==1 else 1
    length=len(game['moves'])
    return [(0.0 if game['result']==3 else 1.0 if m['turn']==winner else -1.0)
            * gamma**(length-i-1) for i,m in enumerate(game['moves'])]


def train(games, init, directory, epochs=5, batch=64, lr=5e-5, seed=0, gamma=0.99, temperature=0.5, weight_max=20.0,
          kl_coef=0.1, value_coef=0.5, wd=1e-4, grad_clip=0.5):
    """复用原特征与网络，按新数据的奖励优势更新策略，记录每轮主要指标。"""
    import numpy as np
    import torch
    from rl.common import Logger, seed_all
    from rl.eval import load_model
    from rl.online_train import games_to_samples
    from rl.model import masked_probs
    seed_all(seed)
    payload=torch.load(init,map_location='cpu')
    filters,layers=int(payload.get('filters',64)),int(payload.get('layers',12))
    net=load_model(str(init),'cpu',filters,layers)
    reference=load_model(str(init),'cpu',filters,layers)
    X,pi,mask,_=games_to_samples(games)
    obs=torch.from_numpy(X.astype(np.float32)); masks=torch.from_numpy(mask.astype(bool))
    actions=torch.from_numpy(pi.argmax(1)).long()
    returns=torch.tensor([r for g in games for r in discounted_returns(g,gamma)],dtype=torch.float32)
    with torch.no_grad():
        values=[]; probabilities=[]
        for start in range(0,len(obs),batch):
            logits,value=reference(obs[start:start+batch])
            values.append(value); probabilities.append(masked_probs(logits,masks[start:start+batch]))
        weights=torch.exp(((returns-torch.cat(values))/temperature).clamp(-6,math.log(weight_max)))
        ref_probs=torch.cat(probabilities)
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    logger=Logger(str(directory/'reward_rl_run'))
    try:
        for epoch in range(epochs):
            net.train(); total={'policy_loss':0.,'value_loss':0.,'kl':0.,'loss':0.}
            for indices in torch.randperm(len(obs)).split(batch):
                logits,value=net(obs[indices]); probs=masked_probs(logits,masks[indices])
                log_probs=torch.log(probs+1e-12)
                policy=-(weights[indices]*log_probs.gather(1,actions[indices,None]).squeeze(1)).mean()
                value_loss=(value-returns[indices]).square().mean()
                ref=ref_probs[indices]
                kl=(ref*(torch.log(ref+1e-12)-log_probs)).sum(1).mean()
                loss=policy+value_coef*value_loss+kl_coef*kl
                if not torch.isfinite(loss):
                    raise ValueError('RL 损失非有限值，已停止且不消费新数据')
                optimizer.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),grad_clip);optimizer.step()
                for name,value in [('policy_loss',policy),('value_loss',value_loss),('kl',kl),('loss',loss)]:
                    total[name]+=value.item()*len(indices)
            metrics={key:value/len(obs) for key,value in total.items()}
            logger.log(epoch+1,**metrics,mean_reward=float(returns.mean()),samples=len(obs))
            print('[REWARD_RL]',epoch+1,metrics,flush=True)
        torch.save({'state_dict':net.state_dict(),'filters':filters,'layers':layers},directory/'reward_rl.pt')
    finally:
        logger.close()
    return filters,layers
