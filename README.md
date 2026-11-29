# 狼吃羊棋 · 服务端驱动的人机对弈

网页提供棋盘、选子和操作面板，Python 服务负责规则、轮次、AI 调用、落子和数据保存。支持执狼、执羊和 AI 观战；不提供联机房间或邀请功能。

## 运行

推荐 Python 3.12。基础网页、随机智能体和对局保存仅使用标准库；神经网络推理和训练需要安装依赖。

```powershell
cd D:\learning\ai\wolf-sheep
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe server.py 8001
```

Linux 已有 Python 3.10 环境时：

```bash
.venv310/bin/python server.py 8001
# 指定数据目录，便于备份或部署
.venv310/bin/python server.py 8001 --data-dir /root/project/wolf-sheep/rl/data
```

打开 http://127.0.0.1:8001/。Nginx 继续转发至 `http://127.0.0.1:8001`。后台运行：

```bash
mkdir -p artifacts
nohup .venv310/bin/python -u server.py 8001 > artifacts/server.log 2>&1 &
```

默认绑定 `127.0.0.1`，可用 `--host 0.0.0.0` 指定监听地址。部署需同时更新后端和 web 文件，并重启服务、强制刷新网页。页面需要 HTTP 服务，不支持直接双击 HTML 离线对弈。

服务器旧 Python 环境若无法安装当前固定版本，可单独生成 Python 3.10 依赖清单，原文件不变：

```bash
sed -e 's/torch==2.15.0+cpu/torch==2.14.1+cpu/' \
    -e 's/numpy==2.3.5/numpy==2.2.6/' requirements.txt > requirements-server.txt
.venv310/bin/python -m pip install -r requirements-server.txt \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

## 结构与职责

```text
server.py                 启动参数、依赖组装入口、退出处理
backend/
  http.py                 HTTP 路由、输入解析、错误响应和静态资源
  service.py              对局用例、规则校验、AI 调用、悔棋、视图快照
  repository.py           SQLite 对局保存及训练 JSONL 归档
  errors.py               可预期业务错误
web/
  game.js                 交互控制器和请求调度
  api.js                  HTTP 请求客户端
  board.js                Canvas 绘制、旋转、点击坐标换算
  ui.js                   状态面板和棋谱渲染
  index.html / style.css  页面结构与样式
ai/                       原有权威规则、协议和智能体（本次未修改）
rl/                       原有训练、评估、导出和推理模型（本次未修改）
tests/                    服务端和前端集成回归
```

详细接口、状态生命周期与约束见 [架构说明](docs/ARCHITECTURE.md)。新应用层每个文件声明职责，每个函数注明输入用途及行为。

## 对局行为与数据

- 服务端是棋盘的唯一来源；前端只提交起点、终点与版本号。
- 人类及 AI 使用同一合法性检查与终局判定，棋谱坐标、存活数量、合法落点均由后端返回。
- 每次落子和悔棋持久化；刷新或重启服务后，可用浏览器保存的对局 ID 恢复。
- 人机悔棋撤销到上一轮人类行动前；观战撤两手。终局后不能悔棋，需新开一局。
- AI 请求失败时停止自动行棋并显示错误；可选择随机智能体或重试，不在浏览器计算替代落子。
- `rl/data/games.sqlite3` 保存当前对局和完整归档；`rl/data/human_games.jsonl` 保持原训练读取格式，终局按对局 ID 去重导出。导出失败后数据库仍保留记录，后续命令或服务启动时重试。
- 对局 ID 是随机访问标识，仅保留在当前浏览器标签页存储中；没有账户体系。
- 数据、模型、虚拟环境和日志都通过 `.gitignore` 排除上传。模型需本地训练或另行部署到 `rl/checkpoints/model.pt`。

## 验证

```bash
python -m unittest discover -s tests -v
python smoke_test.py
# 一个终端启动隔离测试服务
python server.py 18003 --data-dir artifacts/architecture-test
# 另一个终端测试真实 HTTP 和前端控制器
node tests/frontend_test.mjs http://127.0.0.1:18003/
```

## 训练与推理

原训练命令、网络结构和智能体实现保持不变：

```bash
python rl/run_all.py --smoke --data-dir artifacts/smoke/data --ckpt-dir artifacts/smoke/checkpoints
python rl/run_all.py
python rl/export.py --ckpt rl/checkpoints/best.pt
```

训练设计见 [RL 设计文档](docs/RL-DESIGN.md)（其中旧前端接口描述属于重构前设计，当前应用以架构说明为准）。

## 配置化训练

- [监督学习配置](configs/supervised.yaml)
- [强化学习配置](configs/reinforcement.yaml)：先离线奖励RL，再自对弈。

两种模式都可以指定base模型、数据文件及最近N局，默认使用登记最佳模型和最近1000局。不再只训练“未使用”的样本；重复运行可以重用所选对局。当前本地39局不足1000，默认选用全部39局。

```bash
python tools/train.py --config configs/supervised.yaml
python tools/train.py --config configs/reinforcement.yaml
# 先查看实际选择，不执行训练
python tools/train.py --config configs/reinforcement.yaml --dry-run
```

`base_model: best` 可改为具体模型路径；`data.path`指定JSONL数据；`data.recent_games`修改最近局数。评估仍为新旧模型20局，多项分布采样，双方各执狼10局。训练完成后只有直接击败当前登记冠军的候选才能晋升；不会自动覆盖服务模型。

每次独立保存生效YAML配置、模型/数据快照、主要日志、指标和逐局评估。详见 [配置参数说明](docs/TRAINING_CONFIG.md) 和 [模型输入输出与训练算法](docs/TRAINING_LOGIC.md)。旧命令 `python tools/train_version.py` 现在转到默认强化配置，不再处理消费账本。


## 监督学习只用于初始化

训练生命周期为：**一次性监督初始化 → 持续离线奖励RL + 自对弈**。

`configs/supervised.yaml` 仅用于第一阶段初始化；初始化成功后会记录 `rl/checkpoints/training_lifecycle.json`，后续再执行监督配置会明确拒绝。失败且未成功完成的初始化允许重试。重启游戏服务不会触发监督训练。

历史成功的监督训练清单也会被识别为已初始化。本项目已有历史模型，因此直接使用强化配置即可，不需要重新监督初始化：

```bash
python tools/train.py --config configs/reinforcement.yaml
```

后续训练仍按配置选择base模型和最近N局数据。导入已有预训练模型也可以直接进入强化阶段，不强制重做监督学习。
