# 模型、训练逻辑与输入输出

本文对应当前源码：同一策略价值网络，用于离线奖励RL、在线自对弈和实际推理。不同阶段产物是不同权重版本，不是不同网络结构。旧SL流程仍保留为独立工具，当前增量训练不再调用它。

## 1. 公共输入、网络与动作分布

### 游戏状态到特征

服务端 `ai.protocol.GameState`：

| 字段 | 类型 | 含义 |
|---|---|---|
| wolves / sheep | int | 25位位棋盘；位 p=row*5+col，row=0在顶部 |
| turn | int | 0狼、1羊 |
| ply | int | 当前已走手数 |
| history | tuple[str] | 当前局面之前的历史键，供重复规则判断 |

`ai.protocol.legal_moves(state)` 输出合法 `Move(frm,to,capture)` 列表，包含历史重复限制。`rl.features.encode(wolves,sheep,turn,pairs)` 输出 `(16,5,5)`、uint8 特征；送入网络前转换为 float32 并加批维 `(B,16,5,5)`。

16个通道：0狼位置、1羊位置、2空位、3狼回合标记、4–7狼的1至4气、8–11羊的1至4气、12狼可吃子起点、13狼可吃子终点、14当前合法起点、15当前合法终点。

注意：特征本身不编码完整历史或ply；历史由规则层用于合法动作掩码和终局判定。历史对局训练转换沿用基础合法动作集合，未重建历史重复掩码；在线采样则使用完整GameState合法列表。

### PolicyValueNet：同一网络，两种输出

代码：`rl/model.py`。默认12层卷积主干，64通道，ReLU。输入 `(B,16,5,5)`，策略头输出 logits `(B,25,25)`；价值头输出 `(B,)`，tanh范围[-1,1]。动作编号 `a=from*25+to`，共625种；合法掩码 `(B,625)`、bool。

价值输出按当前行棋方视角解释，用于奖励RL价值回归及原PPO采样。

### 统一多项分布采样

`policy_probs(logits,mask,temperature=1.0)`：先按温度缩放logits，再屏蔽非法动作并softmax，输出 `(B,625)` 概率。`sample_action(probs)` 调用 `torch.multinomial(probs,1)`，输出 `(B,)` 的动作编号。

公式：合法动作 `p(a|s) ∝ exp(logit(a)/T)`；非法动作概率为0。T必须为有限正数，当前默认T=1。不是对坐标分别随机，不是均匀随机，也不是argmax。概率大的落点更常出现，但不保证每局都不同；策略高度集中时重复依然可能发生。T>1会更分散，0<T<1更集中。

使用位置：`rl/ppo.py`自对弈采样、`ai/agents/nn_agent.py`实际推理、`rl/eval.py`模型对战。SL分类指标仍可使用argmax，分类指标不属于实际落子。

## 2. 模式A：新增对局离线奖励RL（当前第一阶段）

入口：`tools/reward_rl.py`，由 `tools/train_version.py` 调用。

### 输入

- `rl/data/human_games.jsonl` 中校验通过、配置指定的最近N局有效且不重复的对局。
- 每局包含 result（1狼胜/2羊胜/3和）、human=true和moves。
- 每手至少包含走前wolves、sheep、turn和实际from/to。新记录可有source=human/ai；旧记录未标注操作者，以legacy_unknown统计。整盘人机对局中的人类和AI走子都会用于当前阶段。
- 配置中的base_model，默认best，或明确指定的模型文件。训练前复制成 `init.pt`，固定作为本轮旧模型。

### 转换与奖励

对每手建立特征、基础合法动作mask、实际动作索引。若记录有N手，第i手的目标回报为 `G_i = outcome_value(turn_i,result) * 0.99^(N-i-1)`。当前方最终胜为+1、负为-1、和为0，不能把同一个正奖励同时赋给狼羊。

利用旧模型的价值估计计算冻结权重：`w_i=exp(clamp((G_i-V_old(s_i))/0.5,-6,log(20)))`。策略损失是记录动作的加权负对数概率；价值损失是预测值与G的MSE；额外计算完整合法策略上 `KL(old||new)`。

总损失：`L = mean(-w*log p_new(recorded_action)) + 0.5*MSE(V_new,G) + 0.1*KL(old||new)`。

这是采用AWR思想的离线奖励加权策略/价值更新，并非完整复现某篇论文算法。历史记录没有行为概率，因此不把这些人类动作当成PPO在线采样。手动结束结果也会影响奖励；错误判局会降低训练信号质量。

### 优化与输出

默认5轮，batch=64，AdamW，lr=5e-5，weight_decay=1e-4，梯度裁剪0.5；保留尾批。输出 `reward_rl.pt`（state_dict、filters、layers）。日志：`reward_rl.log`、`reward_rl_run/metrics.jsonl`、TensorBoard；每轮记录策略损失、价值损失、KL、总损失、平均回报和样本数。

## 3. 模式B：PPO自对弈（当前第二阶段）

入口：`rl/selfplay_train.py`，轨迹采集和更新由 `rl/ppo.py` 实现。

### 输入与采样

输入是本轮 `reward_rl.pt`，同时作为固定参考模型。当前策略双方均从标准初局开始，逐手进行合法动作多项分布采样，采样时不反复重置随机种子。

每步保存：obs `(16,5,5)`、mask `(625,)`、动作a、采样时logp、价值估计V、即时奖励r。非终局奖励0；走到终局时依据当前行动方与结果给±1/0。完成整局后才收集下一局，因此实际轨迹步数可能超过每轮目标512。

`collect` 输出 `(obs,masks,acts,old_logp,vals,advs,returns,results)`；前7项首维均为实际采样步数N，最后一项为本轮完成的各局结果。

### 当前GAE/PPO实现细节

保留现有 `gae` 实现：逆序使用 `delta_t=r_t+gamma*V_(t+1)-V_t`，`A_t=delta_t+gamma*lambda*A_(t+1)`，return=A+V；gamma=.99、lambda=.95。该实现没有额外处理狼羊交替时价值视角的符号翻转；这是原有实现的限制，本次采样改动未修正该奖励传播算法。

PPO使用新旧动作概率比、epsilon=.2裁剪，标准化优势，策略损失+0.5价值MSE-0.01熵；加固定参考模型的动作对数概率差正则，系数.1。这里复用原实现的采样动作正则近似，不等于模式A的完整分布KL。默认20轮，每轮目标512步，Adam lr=1e-5，minibatch=128，每轮更新4遍，梯度裁剪.5。

输出 `selfplay/final.pt`；当前增量入口不在阶段内评估随机对手，不选择best.pt。最终导出final为顶层候选 `model.pt`。日志：`selfplay.log`、`selfplay/selfplay_run/metrics.jsonl`及TensorBoard，包括策略/价值损失、熵、近似KL、裁剪比例、完成局数等。

## 4. 模式C：SL监督学习（保留的历史工具）

入口：`rl/sl_train.py`，当前增量训练不使用。输入npz的X `(N,16,5,5)`、pi `(N,625)`、mask `(N,625)`、v `(N,)`。pi可为专家概率或one-hot动作，v为结果价值。

损失：专家策略交叉熵+lambda_v价值MSE，默认lambda_v=.1。使用AdamW和OneCycleLR，内部默认10%样本验证；训练drop_last=True。输出 `sl_policy.pt`、`sl_args.json`和sl_run日志；验证指标为策略top1/top3与价值MAE。旧 `rl/run_all.py` 仍是数据生成→SL→PPO的独立流程，不是现在的增量入口。

## 5. 模式D：实际服务端推理

`GameService.move` 检查轮次后，调用 `NNNetAgent.choose_move(GameState)`。默认加载 `rl/checkpoints/model.pt`，可用WS_MODEL环境变量或model_path指定；模型包含state_dict和filters/layers。

输入GameState → 完整合法动作 → 特征和mask → 网络logits → T=1多项分布 → a → from/to/capture的Move。服务端再次校验合法性、应用规则并保存SQLite，前端只显示快照。无合法动作抛NoLegalMove。未部署候选模型时，游戏仍使用原部署模型权重，但新采样逻辑需重启服务才生效。

## 6. 模式E：新旧模型评估

旧模型是本轮训练前固定的init.pt，新模型是两阶段结束后的model.pt。`play_match` 固定20局，新模型执狼10局、执羊10局；双方均T=1多项分布采样。第g局种子为seed+g，不同局种子不同；相同配置重跑可复现。每局从标准初局开始，重复局面、无合法动作和240手上限仍由原规则判定。

输出evaluation.json：胜/负/和、20局数量、阵营次数、`score_rate=(win+draw/2)/20`、采样策略和seed。输出evaluation_games.jsonl：逐局seed、阵营、结果、手数及每手坐标；用于核查实际策略多样性。20局存在采样方差，不能据一次微小领先宣称稳定提升。旧贪心评估结果与新采样评估不宜直接横比。

## 7. 当前配置化编排

入口已切换为 `python tools/train.py --config configs/reinforcement.yaml` 或 `configs/supervised.yaml`，旧train_version.py仅作为兼容入口。

两种模式均从配置的base_model和data.path开始，默认best和最近1000局有效唯一对局，不依赖已使用标记。监督模式直接SL后评估，强化模式依次离线奖励RL、自对弈后评估。默认参数见两份YAML，字段含义、模型晋升和版本产物见 [TRAINING_CONFIG.md](TRAINING_CONFIG.md)。

### 无训练的随机智能体

`ai/agents/random.py` 是规则基线：输入GameState，从完整合法动作列表均匀随机选取Move，不使用网络、梯度或检查点。
