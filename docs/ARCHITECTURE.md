# 服务端驱动架构

## 依赖方向

浏览器 `game.js` 调用 `api.js`，并用 `board.js`、`ui.js` 展示返回值。
服务启动入口组装 `HTTP → GameService → GameRepository`。GameService 复用 `ai.protocol` 和原有 `get_agent().choose_move()`；不复制规则，也不修改训练算法。

HTTP 层不直接操作 SQL；仓库不计算棋规；视图不推断走法或终局。仅控制器持有忙碌、选中和旋转等显示状态。

## HTTP 接口

所有响应使用 JSON，业务错误统一为 `{"error":"说明"}`。

| 方法和路径 | 作用 | 请求字段 |
|---|---|---|
| GET /api/agents | 可用智能体 | 无 |
| POST /api/games | 新局 | side: wolf/sheep/spectator；agent: nn/random |
| GET /api/games/{id} | 获取保存的局面 | 无 |
| POST /api/games/{id}/move | 人类落子 | version、from、to |
| POST /api/games/{id}/ai | 执行一手原智能体推理 | version、可选 agent |
| POST /api/games/{id}/undo | 撤销上一轮 | version |
| POST /api/games/{id}/finish | 手动结束并归档 | version、result: 1/2/3 |

快照包含 `id/version/side/agent/turn/ply/pieces/counts/legal_moves/moves/over/result/human_turn/needs_ai/can_undo`。
`pieces` 是位置和阵营；`legal_moves` 是服务端合法起终点；`moves` 含走前位棋盘、走子坐标、吃子标志、名称及操作者，兼容现有训练记录。

HTTP 不再开放联机、任意局面 AI 计算或前端直接上报整盘记录的旧接口。后端不接受浏览器作为权威提供的棋子数量、历史或胜负推断。手动结束是明确的用户命令，与自动规则终局分开标注。

## 状态和事务

1. 创建对局：服务端生成随机 ID 和标准初局，存入 SQLite。
2. 落子：检查请求版本、操作者轮次、合法走法，再追加走前状态与棋谱。
3. 终局：用原规则计算；同一事务保存局面及唯一归档记录。
4. 响应：服务端生成渲染快照；前端确认响应后更新画面。
5. 出错：业务异常回滚事务，返回 400/404/409/503；前端恢复权威快照并停止自动请求。
6. 恢复：浏览器只保存对局 ID。页面刷新通过 GET 恢复，服务重启通过 SQLite 恢复。

SQLite `BEGIN IMMEDIATE` 将写命令串行化，版本号避免重复请求重复落子。AI 推理也在该写事务内；适合当前单进程、小规模部署，大规模部署时可引入逐局队列并把推理移至事务外，再以版本比较提交。当前不增加消息队列或联机状态。

SQLite 为权威存储，JSONL 是供原训练脚本读取的派生归档。导出先查对局 ID 避免进程在写文件后中断造成重复，保留旧 JSONL 内容。备份时停止服务或使用 SQLite 备份工具，并保存同目录 JSONL；部署和 Git 上传不包含这些数据。

## 验证边界

服务测试覆盖轮次、非法走子、重复并发、版本冲突、悔棋、恢复、终局、JSONL 去重、推理失败、请求解析和旧路由移除。前端测试通过真实 HTTP 服务验证 API、控制器点击、AI 轮次和悔棋，并检查旋转后 25 个位置均可正确命中。训练与推理实现是否未改动可用 `git diff -- ai/ rl/` 核对。
