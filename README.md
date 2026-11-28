# 狼吃羊棋 · Web 版(Wolf & Sheep)

一个"狼吃羊棋"(Wolf & Sheep)的网页复刻:**前端**负责棋盘与交互,**Python** 负责 AI。
AI 当前为**随机智能体**(占位实现),但已预留清晰的接口,后续可无缝替换为上游
[lang-chi-yang-qi](https://github.com/0irina/lang-chi-yang-qi) 项目的逆向破解引擎
(96 亿局面表 / 精确距离表 / 高压走廊开局库)。

## 规则(与上游项目一致)

- 5×5 棋盘,**3 狼**(顶行中间 B5/C5/D5)**15 羊**(下三行),狼先手;
- 双方轮流,每回合动一个棋子,上下左右走一格;
- 吃子:狼与羊在同一直线、中间恰好隔 1 个空格时,狼跳 2 格落到羊的位置吃掉;
- 终局:**羊剩 3 只 = 狼胜**;**狼无路可走 = 羊胜**;**羊无路可走 = 狼胜**;
- 循环局面 = 和棋(重复规则不对称:狼可重复,羊必须变招;三重复 / 240 手判和)。

> 初始局面狼首着唯一正招为 `C5→C3` 吃(其余 7 手全输)——随机 AI 只是占位,不代表最优。

## 目录结构

```
wolf-sheep/
├─ server.py              # Python 标准库 HTTP 服务器(托管前端 + AI 接口)
├─ ai/
│  ├─ rules.py            # 权威规则(位棋盘,与上游 solver/rules.py 语义一致)
│  ├─ protocol.py         # 状态/着法类型 + JSON 契约 + 合法性 + 终局判定
│  └─ agents/
│     ├─ base.py          # Agent 抽象基类(choose_move 接口)
│     ├─ random.py        # 随机智能体(占位)
│     └─ __init__.py      # 智能体注册表
└─ web/
   ├─ index.html          # 界面
   ├─ style.css           # 样式
   └─ game.js             # 前端逻辑(规则镜像 + 交互 + 调 AI)
```

## 运行

基础网页服务只需 Python 标准库；神经网络推理和训练请先安装下方独立环境。推荐 Python 3.12。

```bash
python server.py            # 默认端口 8000
# 或指定端口: python server.py 9000
```

然后浏览器打开 <http://127.0.0.1:8000/> 即可。

> 前端在连接不上 Python 服务时会自动回退到浏览器本地随机 AI,游戏仍可独立运行
> (直接双击 `web/index.html` 也能玩,只是 AI 用本地 JS 随机)。

## 基本功能

- **选择阵营**:🐺 狼 / 🐑 羊 / 👀 观战(AI 对 AI),点击即重开;
- **重开**:回到初始局面(保留当前阵营);
- **悔棋**:撤销到轮到你(对 AI 时撤一整轮);
- 当前行棋方、双方存活数、回合数、胜负/和棋提示、棋谱记录、吃子高亮。

## AI 接口(预留,便于后续扩展)

前端与 Python 之间唯一的 JSON 契约:

**`POST /api/move`** —— 请求一着:

```json
{
  "wolves": 14,           // 狼的位棋盘(int,bits 0..24)
  "sheep": 33538048,      // 羊的位棋盘(int)
  "turn": "W",            // "W"=狼行棋 | "S"=羊行棋
  "ply": 0,               // 回合数(可选)
  "history": ["14:33538048:W"],  // 历史局面键(可选,用于羊变招)
  "agent": "random"       // 智能体名(可选,默认 random)
}
```

响应:

```json
{ "from": 2, "to": 12, "capture": true, "name": "C5→C3吃", "agent": "random" }
```

其它接口:`GET /api/agents`(列出智能体)、`POST /api/legal`(返回全部合法着法)。

### 接入真正的引擎

只需在 `ai/agents/` 下新增一个继承 `Agent` 的类并实现 `choose_move(state) -> Move`,
再到 `ai/agents/__init__.py` 的 `AGENTS` 注册即可,前端无需改动:

```python
# ai/agents/solver.py (示意)
from ..protocol import GameState, Move
from .base import Agent

class SolverAgent(Agent):
    name = "solver"
    def choose_move(self, state: GameState) -> Move:
        # TODO: 查询 96 亿局面破解表 / 精确距离表 / 高压走廊开局书
        return Move(from_=..., to=..., capture=...)
```

## 自检

```bash
python -c "from ai.protocol import GameState, legal_moves, terminal_outcome; \
s=GameState(); print('初始狼合法着法数:', len(legal_moves(s))); print('终局?', terminal_outcome(s))"
```

预期输出 `初始狼合法着法数: 8`、`终局? (False, None)`。

## 强化学习训练(类 AlphaGo)

完整设计见 [docs/RL-DESIGN.md](docs/RL-DESIGN.md)。两阶段:SL(监督学习)→ PPO(自对弈强化)。
依赖 `torch`、`tensorboard`、`matplotlib`、`tqdm`(通过 requirements.txt 安装)。

```bash
# 一键训练:数据生成 -> SL -> PPO -> 导出 -> 评估
python rl/run_all.py                  # 完整训练(默认约 15~20 分钟,CPU)
python rl/run_all.py --smoke          # 极简冒烟,秒级验证全流程
python rl/run_all.py --games 150 --sims 25 --ppo-iters 40   # 更强/更慢

# 或分步执行
python rl/data_gen.py --games 80 --sims 15 --augment        # 1. MCTS 专家自对弈生成 SL 数据
python rl/sl_train.py                                       # 2. 监督学习
python rl/ppo.py --init rl/checkpoints/sl_policy.pt         # 3. PPO 自对弈
python rl/export.py --ckpt rl/checkpoints/best.pt           # 4. 导出部署模型 model.pt
python rl/eval.py --model rl/checkpoints/model.pt           # 5. 模型 vs 随机 评估
```

- **产物**:`rl/data/sl_data.npz`(结构化数据)、`rl/checkpoints/sl_policy.pt`(SL 模型)、
  `rl/checkpoints/best.pt`(PPO 最佳)、`rl/checkpoints/model.pt`(部署用)。
- **日志与可视化**:TensorBoard 标量在 `rl/checkpoints/{sl_run,ppo_run}/tb` 下,
  结构化日志在对应目录 `metrics.jsonl`。启动面板:`tensorboard --logdir rl/checkpoints`。
- **接入前端**:训练完成后,`ai/agents/nn_agent.py` 已注册为 `nn` 智能体;把
  `ai/agents/__init__.py` 的 `DEFAULT_AGENT` 改为 `"nn"`(或前端去掉 `agent` 字段)即可用模型对弈。

## 说明

- 位棋盘编号 `0..24`(`pos = row*5 + col`,row=0 为顶行),坐标记号如 `C3`
  (列 A–E 左→右、行 1–5 下→上),与上游项目完全一致,方便后续对接破解表。
- 本项目为独立复刻,不依赖上游仓库的 27GB 数据表;随机 AI 仅作占位,可由上述 RL 模型替换。

## Windows 独立环境（已验证）

Python 3.12，CPU：torch 2.15.0+cpu、numpy 2.3.5、matplotlib 3.11.2、tensorboard 2.21.0。

```powershell
cd D:\learning\ai\wolf-sheep
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe server.py
```

打开 http://127.0.0.1:8000/。无需激活环境，直接使用环境内的 Python 即可。
`requirements.txt` 是主要依赖，`requirements-lock.txt` 固定本次验证的全部依赖版本。

验证命令：

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe smoke_test.py
node js_test.mjs
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe rl/run_all.py --smoke --data-dir artifacts/smoke/data --ckpt-dir artifacts/smoke/checkpoints
```

2026-11-28 验证：Python 3000 局随机对弈、JS 规则检查、HTTP 首页、nn 合法着法接口及训练五阶段均通过。
冒烟训练仅验证流程，10 局评估为 0 胜 1 负 9 和，不代表训练充分的棋力。
冒烟产物写入 artifacts/smoke，不覆盖已有 rl/checkpoints/model.pt。
仓库仅包含源码和依赖清单；虚拟环境、模型、训练日志及棋局数据不上传。使用 nn 智能体前需训练或另行获取部署模型。

## 联机双人对战

点击“创建房间”后使用“复制受邀者链接”给朋友，地址栏为自己的进入链接。每局创建时随机分配狼羊，邀请方和受邀方阵营相反且固定，双方都从己方在下的视角操作，棋盘相差 180 度。对手加入后狼先行，双方轮流落子；界面显示等待对手、轮到你走及提交状态。

走子、合法性和重复局面由服务器确认。当前地址带有专属玩家身份，复制受邀者链接按钮生成另一条身份链接。身份以链接中的随机凭证确定，不依赖浏览器缓存；在新浏览器打开自己的链接也可恢复原阵营。只修改 role 参数不能切换身份。持有同一身份链接的页面代表同一个玩家。邀请链接基于当前网页地址生成，支持 HTTP、HTTPS 及以 `/game/` 为前缀的部署。

联机期间禁用单方重开、悔棋、切换阵营和手动判结果；新对局可退出后另建房间。房间保存在服务进程内存中，重启服务后需重新创建。

回归验证（在项目目录运行）：

```bash
python test_online.py
# 在另一个终端启动专用测试服务
python server.py 18001
# 再执行两份真实前端逻辑与 HTTP 服务的集成测试
node online_test.mjs http://127.0.0.1:18001/
```
