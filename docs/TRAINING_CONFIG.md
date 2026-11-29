# YAML配置化训练

## 初始化与持续训练配置

- `configs/supervised.yaml`（仅一次性初始化）：指定base和数据 → SL监督训练 → 导出模型 → 新旧采样对战20局。
- `configs/reinforcement.yaml`：指定base和数据 → 离线奖励RL → PPO自对弈 → 导出模型 → 新旧采样对战20局。

```bash
python tools/train.py --config configs/supervised.yaml
python tools/train.py --config configs/reinforcement.yaml
# 兼容原入口，默认使用强化配置
python tools/train_version.py
```

## 通用参数

```yaml
base_model: best
data:
  path: rl/data/human_games.jsonl
  recent_games: 1000
```

`data.path` 指向JSONL对局数据，每局需包含human=true、result与moves，moves至少含wolves/sheep/turn/from/to。先校验有效记录，再按对局ID和核心内容去重，保留重复记录的最新一条，最后按文件追加顺序取最近N局。不足N局时使用全部有效记录。`recent_games` 必须为正整数。

每次都按配置重新选择数据，允许反复训练同一批指定对局。不再读取、清除或写入training_state.sqlite3的使用标记。该旧账本保留用于历史审计，但不会限制当前训练。

相对路径统一以项目根目录为准，支持绝对路径。`output_dir` 决定版本保存目录。

## best的定义

`base_model` 可以是模型文件路径，或特殊值best。best按顺序解析：

1. `rl/checkpoints/model_registry.json` 登记的冠军模型。
2. 最近一次有效候选循环赛报告的winner。
3. `rl/checkpoints/best.pt`，最后回退到部署model.pt。

不会把“最新训练出来的模型”直接当成“最好”。每次评估后，只有新模型直接对战已登记冠军得分率>0.5时才晋升，否则保留冠军。若手动指定的base并非冠军，击败该base不会直接晋升。20局判断存在采样方差，这只是当前项目的登记标准，不表示全局最优。

训练不会自动覆盖正在服务的部署模型。每次manifest和plan记录实际base文件与选择依据，init.pt保留旧权重副本。

## 监督学习参数

`training` 中可设置epochs、batch、lr、val_frac、wd、lambda_v。流程沿用原sl_train.py：策略交叉熵+lambda_v价值MSE。验证集按样本划分；如批量超过训练样本数量，会缩小有效batch并记录effective_training。样本太少无法划分验证集则明确报错。输出sl_policy.pt、model.pt和supervised.log、sl_run/。

## 强化学习参数

`offline`：epochs、batch、lr控制优化；gamma控制终局回报折扣；temperature为AWR优势权重温度；weight_max控制最大权重；kl_coef、value_coef、wd、grad_clip分别控制旧策略约束、价值损失、权重衰减和梯度裁剪。这里的temperature不是实际走子采样温度。

第一阶段使用指定对局的最终胜负构造奖励，进行优势加权策略与价值更新，输出reward_rl.pt。第二阶段必须加载本轮reward_rl.pt，不能跳回base。

`selfplay`：iters、steps、minibatch、epochs、lr控制PPO采样和更新；gamma、lam用于GAE；eps为裁剪范围；c1为熵奖励；c2为价值损失；kl_coef约束相对第一阶段参考策略的变化。第二阶段始终使用合法动作多项分布采样，当前训练采样温度固定1。输出selfplay/final.pt及导出的顶层model.pt。

## 评估和复现

`evaluation.games`固定20，双方各执狼10局，`evaluation.temperature`可修改且必须>0。`runtime.seed`固定后可重现采样评估，threads控制CPU线程数。配置不接受未知字段或无效数值，避免拼错参数却继续运行。

```bash
# 只查看实际数据和模型，不训练或写使用标记
python tools/train.py --config configs/reinforcement.yaml --dry-run
# 临时覆盖，无需改配置文件
python tools/train.py --config configs/reinforcement.yaml \
  --base-model rl/checkpoints/model.pt \
  --data rl/data/human_games.jsonl --recent-games 500
```

## 每次版本产物

独立目录：`rl/checkpoints/versions/模式_时间_唯一后缀/`。

- config.yaml：本次最终生效配置；命令行覆盖已合并。
- plan.json / data_stats.json：数据来源哈希、总数量、实际选中数量、base解析结果。
- human_games.snapshot.jsonl / init.pt：本次选定对局和初始化模型快照。
- train.log、阶段日志与TensorBoard：过程、异常和训练指标。
- evaluation.json / evaluation_games.jsonl：20局汇总与逐局坐标、阵营、种子。
- manifest.json：阶段、成功/失败、有效参数、模型哈希和是否晋升。

旧版本文件不会覆盖；模型、数据、日志均不上传Git。

详细网络张量、损失和原有算法限制见 [TRAINING_LOGIC.md](TRAINING_LOGIC.md)。该文档中旧增量入口说明已由本配置流程替代。


## 监督学习只用于初始化

训练生命周期为：**一次性监督初始化 → 持续离线奖励RL + 自对弈**。

`configs/supervised.yaml` 仅用于第一阶段初始化；初始化成功后会记录 `rl/checkpoints/training_lifecycle.json`，后续再执行监督配置会明确拒绝。失败且未成功完成的初始化允许重试。重启游戏服务不会触发监督训练。

历史成功的监督训练清单也会被识别为已初始化。本项目已有历史模型，因此直接使用强化配置即可，不需要重新监督初始化：

```bash
python tools/train.py --config configs/reinforcement.yaml
```

后续训练仍按配置选择base模型和最近N局数据。导入已有预训练模型也可以直接进入强化阶段，不强制重做监督学习。
