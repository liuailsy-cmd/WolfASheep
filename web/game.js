/** 交互控制器：收集操作、调用后端、调度 AI 请求和刷新视图；不包含棋规。 */
import {GameApi} from './api.js';
import {createBoard} from './board.js';
import {element, renderPanel, showError, markSegment} from './ui.js';

const api = new GameApi();
let snapshot = null, selected = null, busy = false, rotated = false;
let agent = 'nn', manualResult = null, aiTimer = null;
const board = createBoard(element('board'), selectPosition);

/** 取消尚未执行的 AI 请求，避免悔棋或重开后旧定时器继续落子。 */
function cancelTimer() { clearTimeout(aiTimer); aiTimer = null; }

/** 将服务端快照交给视图，局部状态仅包含选择和视角。 */
function render() {
  renderPanel(snapshot, busy, agent);
  board.draw(snapshot, selected, (snapshot?.side === 'wolf') !== rotated);
}

/** 保存对局标识便于刷新恢复，不在浏览器保存棋盘或走子历史。 */
function remember(id) {
  try { sessionStorage.setItem('wolf-sheep-game', id); } catch (_) { /* 禁止浏览器存储不影响当前对局。 */ }
}

/** 调度下一次 AI 请求；真正的 AI 轮次判定及落子由后端负责。 */
function scheduleAi() {
  cancelTimer();
  if (snapshot?.needs_ai && !busy) aiTimer = setTimeout(() => command('ai', {agent}), 500);
}

/** 串行执行请求，只接受服务端快照；错误时停止自动走子并提供重试。 */
async function request(operation) {
  if (busy) return;
  cancelTimer(); busy = true; selected = null;
  element('btnRetry').classList.add('hidden');
  render();
  let failure = null;
  try {
    snapshot = await operation();
    remember(snapshot.id);
  } catch (error) {
    failure = error;
    // 失败可能发生在服务器已提交之后，恢复权威状态而非本地回滚猜测。
    if (snapshot) {
      try { snapshot = await api.get(snapshot.id); } catch (_) { /* 保留最后确认的画面。 */ }
    }
  } finally {
    busy = false; render();
    if (failure) showError(failure.message);
    else scheduleAi();
  }
}

/** 提交人类落子、AI、悔棋或终局命令。 */
function command(action, body = {}) {
  if (!snapshot) return;
  return request(() => api.command(snapshot, action, body));
}

/** 创建标准新局，阵营由用户选择；清理手动结果和视角。 */
function restart(side = snapshot?.side || 'wolf') {
  if (busy) return;
  rotated = false; manualResult = null;
  markSegment('endSeg', 'result', null);
  return request(() => api.create(side, agent));
}

/** 点击命中服务端合法落点时提交命令，选子仅用于高亮。 */
function selectPosition(position) {
  if (busy || !snapshot?.human_turn || snapshot.over) return;
  const move = snapshot.legal_moves.find(m => m.from === selected && m.to === position);
  if (move) { command('move', {from: move.from, to: move.to}); return; }
  selected = snapshot.legal_moves.some(m => m.from === position) ? position : null;
  render();
}

/** 统一绑定互斥按钮，通过 data 属性表达用户意图。 */
function bindSegment(id, callback) {
  element(id).addEventListener('click', event => {
    const button = event.target.closest('button');
    if (button && !busy) callback(button);
  });
}

/** 绑定纯交互事件，所有改变局面的动作均进入后端命令。 */
function bindEvents() {
  bindSegment('sideSeg', button => restart(button.dataset.side));
  bindSegment('aiSeg', button => {
    agent = button.dataset.agent; render(); scheduleAi();
  });
  bindSegment('endSeg', button => {
    manualResult = Number(button.dataset.result);
    markSegment('endSeg', 'result', button.dataset.result);
  });
  element('btnRestart').addEventListener('click', () => restart());
  element('btnUndo').addEventListener('click', () => command('undo'));
  element('btnFlip').addEventListener('click', () => {rotated = !rotated; render();});
  element('btnEndGame').addEventListener('click', () => {
    if (manualResult === null) {showError('请先选择结束结果'); return;}
    command('finish', {result: manualResult});
  });
  element('btnRetry').addEventListener('click', () => snapshot
    ? request(() => api.get(snapshot.id)) : restart());
}

/** 启动界面并恢复服务端对局，已失效的 ID 才会自动创建新局。 */
async function initialize() {
  bindEvents();
  let saved = null;
  try { saved = sessionStorage.getItem('wolf-sheep-game'); } catch (_) {}
  await request(async () => {
    if (saved) {
      try {
        const restored = await api.get(saved); agent = restored.agent; return restored;
      } catch (error) { if (error.status !== 404) throw error; }
    }
    return api.create('wolf', agent);
  });
}

initialize();
