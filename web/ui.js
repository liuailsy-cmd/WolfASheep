/** 面板视图：将服务端快照显示为文字、按钮状态和棋谱。 */
export const element = id => document.getElementById(id);

/** 同步一组互斥按钮的选中态。 */
export function markSegment(id, key, value) {
  element(id).querySelectorAll('button').forEach(button => {
    button.classList.toggle('active', button.dataset[key] === value);
  });
}

/** 显示网络或 AI 错误，并为恢复提供明确入口。 */
export function showError(message) {
  element('aiHint').textContent = message;
  element('btnRetry').classList.remove('hidden');
}

/** 渲染棋谱，使用服务端提供的坐标名称和走子来源。 */
function renderLog(moves) {
  const list = element('moveLog'); list.replaceChildren();
  moves.forEach((move, index) => {
    const li = document.createElement('li');
    li.textContent = `${index+1}. ${move.turn === 0 ? '狼' : '羊'} ${move.name} · ${move.source === 'ai' ? 'AI' : '你'}`;
    list.appendChild(li);
  });
  list.scrollTop = list.scrollHeight;
}

/** 更新所有面板状态，不推断规则、胜负或轮次。 */
export function renderPanel(snapshot, busy, agent) {
  for (const id of ['sideSeg', 'aiSeg', 'endSeg']) {
    element(id).querySelectorAll('button').forEach(b => {b.disabled = busy;});
  }
  element('btnRestart').disabled = busy;
  element('btnUndo').disabled = busy || !snapshot?.can_undo;
  element('btnEndGame').disabled = busy || !snapshot || snapshot.over;
  element('btnRetry').disabled = busy;
  markSegment('aiSeg', 'agent', agent);
  if (!snapshot) return;
  markSegment('sideSeg', 'side', snapshot.side);
  element('turnText').textContent = snapshot.over ? '对局结束' : busy ? '处理中…' : snapshot.turn === 'W' ? '狼' : '羊';
  element('turnText').className = 'turn ' + (snapshot.turn === 'W' ? 'wolf' : 'sheep');
  element('wolfCount').textContent = snapshot.counts.wolf;
  element('sheepCount').textContent = snapshot.counts.sheep;
  element('plyCount').textContent = snapshot.ply;
  element('sideHint').textContent = {wolf:'你执狼，狼先手。', sheep:'你执羊，AI 狼先手。', spectator:'观战：AI 对 AI。'}[snapshot.side];
  const banner = element('resultBanner');
  banner.className = snapshot.over ? 'result' : 'result hidden';
  banner.textContent = {1:'🐺 狼胜！', 2:'🐑 羊胜！', 3:'🤝 和棋'}[snapshot.result] || '';
  element('aiHint').textContent = busy ? '服务端处理中…' : '棋盘与记录已由服务端保存';
  element('aiAgentHint').textContent = agent === 'nn' ? '当前：神经网络（需要部署模型）' : '当前：随机智能体';
  renderLog(snapshot.moves);
}
