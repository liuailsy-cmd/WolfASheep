/* 狼吃羊棋 · 前端游戏逻辑
 * 规则与 ai/rules.py 保持一致(位棋盘 0..24)。
 * 人机对弈时,AI 优先请求 Python 服务(/api/move),失败则回退本地随机。
 */
"use strict";

// ---------- 常量与规则(位棋盘) ----------
const SIZE = 5, N = 25, ALL_MASK = (1 << 25) - 1;
const WOLF = 0, SHEEP = 1;
const WOLF_WIN = 1, SHEEP_WIN = 2, DRAW = 3;
const COLS = "ABCDE";
const MAX_PLIES = 240;

const INIT_WOLVES = (1 << 1) | (1 << 2) | (1 << 3);
let INIT_SHEEP = 0;
for (let r = 2; r < 5; r++) for (let c = 0; c < 5; c++) INIT_SHEEP |= 1 << (r * 5 + c);

const NEIGH = (() => {
  const n = [];
  for (let p = 0; p < N; p++) {
    const r = (p / 5) | 0, c = p % 5, l = [];
    if (r > 0) l.push(p - 5);
    if (r < 4) l.push(p + 5);
    if (c > 0) l.push(p - 1);
    if (c < 4) l.push(p + 1);
    n.push(l);
  }
  return n;
})();

function popcount(x) { let n = 0; while (x) { x &= x - 1; n++; } return n; }
function bitIndex(x) { return 31 - Math.clz32(x); }
function positions(mask) {
  const r = []; let x = mask;
  while (x) { const lsb = x & -x; r.push(bitIndex(lsb)); x ^= lsb; }
  return r;
}

function wolfMoves(wolves, sheep) {
  const res = [], empty = ~(wolves | sheep) & ALL_MASK;
  let w = wolves;
  while (w) {
    const lsb = w & -w, p = bitIndex(lsb); w ^= lsb;
    const r = (p / 5) | 0, c = p % 5;
    for (const q of NEIGH[p]) if ((empty >> q) & 1) res.push({ from: p, to: q, capture: false });
    if (r >= 2) { const mid = p - 5, tgt = p - 10; if (((empty >> mid) & 1) && ((sheep >> tgt) & 1)) res.push({ from: p, to: tgt, capture: true }); }
    if (r <= 2) { const mid = p + 5, tgt = p + 10; if (((empty >> mid) & 1) && ((sheep >> tgt) & 1)) res.push({ from: p, to: tgt, capture: true }); }
    if (c >= 2) { const mid = p - 1, tgt = p - 2; if (((empty >> mid) & 1) && ((sheep >> tgt) & 1)) res.push({ from: p, to: tgt, capture: true }); }
    if (c <= 2) { const mid = p + 1, tgt = p + 2; if (((empty >> mid) & 1) && ((sheep >> tgt) & 1)) res.push({ from: p, to: tgt, capture: true }); }
  }
  return res;
}

function sheepMoves(wolves, sheep) {
  const res = [], empty = ~(wolves | sheep) & ALL_MASK;
  let s = sheep;
  while (s) {
    const lsb = s & -s, p = bitIndex(lsb); s ^= lsb;
    for (const q of NEIGH[p]) if ((empty >> q) & 1) res.push({ from: p, to: q, capture: false });
  }
  return res;
}

function applyWolfMove(wolves, sheep, f, t) { return [(wolves ^ (1 << f)) | (1 << t), sheep & ~(1 << t)]; }
function applySheepMove(wolves, sheep, f, t) { return [wolves, (sheep ^ (1 << f)) | (1 << t)]; }

function key(wolves, sheep, turn) { return wolves + ":" + sheep + ":" + turn; }

function legalMoves(state) {
  const { wolves, sheep, turn, history } = state;
  let moves = turn === WOLF ? wolfMoves(wolves, sheep) : sheepMoves(wolves, sheep);
  // 重复规则不对称:羊必须变招,狼可重复
  if (turn === SHEEP && history.length) {
    const seen = new Set(history);
    moves = moves.filter(m => {
      const [w2, s2] = applySheepMove(wolves, sheep, m.from, m.to);
      return !seen.has(key(w2, s2, WOLF));
    });
  }
  return moves;
}

function gameStatus(state) {
  if (popcount(state.sheep) <= 3) return { over: true, result: WOLF_WIN };
  if (legalMoves(state).length === 0) return { over: true, result: state.turn === WOLF ? SHEEP_WIN : WOLF_WIN };
  if (state.ply >= MAX_PLIES) return { over: true, result: DRAW };
  const k = key(state.wolves, state.sheep, state.turn);
  let cnt = 0; for (const h of state.history) if (h === k) cnt++;
  if (cnt >= 2) return { over: true, result: DRAW }; // 三重复
  return { over: false, result: null };
}

function posName(p) { return COLS[p % 5] + (5 - ((p / 5) | 0)); }
function formatMove(m) { return posName(m.from) + "→" + posName(m.to) + (m.capture ? "吃" : ""); }

// ---------- 游戏状态 ----------
let humanSide = "wolf"; // wolf | sheep | spectator
let game = null;
let selected = null;
let gameOver = false;
let result = null;
let thinking = false;
let aiOnline = true;
let aiAgent = "nn"; // nn | random
let aiToken = 0;
let aiTimer = null;
let undoStack = [];
let moveLog = [];
let gameRecord = [];

function freshState() {
  return { wolves: INIT_WOLVES, sheep: INIT_SHEEP, turn: WOLF, ply: 0, history: [] };
}
function cloneState(s) { return { wolves: s.wolves, sheep: s.sheep, turn: s.turn, ply: s.ply, history: s.history.slice() }; }
function pieceAt(p) {
  if ((game.wolves >> p) & 1) return WOLF;
  if ((game.sheep >> p) & 1) return SHEEP;
  return null;
}
function humanPiece() { return humanSide === "wolf" ? WOLF : humanSide === "sheep" ? SHEEP : null; }
function needsAi() { if (onlineMode) return false; if (thinking || gameOver) return false; if (humanSide === "spectator") return true; return game.turn !== humanPiece(); }

// ---------- 画布 ----------
const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const CSS_SIZE = 600;
const CELL = 112, MARGIN = (CSS_SIZE - CELL * 4) / 2; // 76
const PIECE_R = CELL * 0.36;

function setupCanvas() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = CSS_SIZE * dpr;
  canvas.height = CSS_SIZE * dpr;
  canvas.style.width = "100%";
  canvas.style.height = "auto";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function pt(r, c) { return { x: MARGIN + c * CELL, y: MARGIN + r * CELL }; }

// 阵营方向：双方相差 180 度，己方始终位于底部
let boardFlipped = false;  // 手动旋转开关
function flipped() { return onlineMode ? onlineSide === "W" : (humanSide === "wolf") !== boardFlipped; }  // XOR: 自动和手动叠加
// 逻辑位置(0..24) -> 显示行列(旋转 180 度)
function displayRowCol(p) {
  const r = (p / 5) | 0, c = p % 5;
  return { r: flipped() ? 4 - r : r, c: flipped() ? 4 - c : c };
}
function displayPoint(p) {
  const { r, c } = displayRowCol(p);
  return { x: MARGIN + c * CELL, y: MARGIN + r * CELL };
}
// 显示行列 -> 逻辑位置
function logicalFromDisplay(dr, dc) {
  const r = flipped() ? 4 - dr : dr;
  return r * 5 + (flipped() ? 4 - dc : dc);
}

function render() {
  if (!game) return;
  const last = moveLog.length ? moveLog[moveLog.length - 1] : null;
  // 背景
  const bg = ctx.createLinearGradient(0, 0, CSS_SIZE, CSS_SIZE);
  bg.addColorStop(0, "#ecd4a4"); bg.addColorStop(1, "#d9b983");
  ctx.fillStyle = bg;
  roundRect(0, 0, CSS_SIZE, CSS_SIZE, 14); ctx.fill();

  // 网格线
  ctx.strokeStyle = "#8a6a44"; ctx.lineWidth = 2; ctx.lineCap = "round";
  for (let c = 0; c < 5; c++) {
    const a = pt(0, c), b = pt(4, c);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
  for (let r = 0; r < 5; r++) {
    const a = pt(r, 0), b = pt(r, 4);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
  // 交叉点
  ctx.fillStyle = "#8a6a44";
  for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
    const p = pt(r, c);
    ctx.beginPath(); ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2); ctx.fill();
  }

  // 坐标标签
  ctx.fillStyle = "#7a5c3d"; ctx.font = "600 16px 'Segoe UI', 'Microsoft YaHei', sans-serif";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (let c = 0; c < 5; c++) ctx.fillText(COLS[flipped() ? 4 - c : c], pt(0, c).x, MARGIN - 40);
  for (let dr = 0; dr < 5; dr++) {
    const r = flipped() ? 4 - dr : dr;
    ctx.textAlign = "right"; ctx.fillText(String(5 - r), MARGIN - 42, MARGIN + dr * CELL); ctx.textAlign = "center";
  }

  // 最后一步高亮
  if (last) {
    const f = displayPoint(last.from), t = displayPoint(last.to);
    ctx.fillStyle = "rgba(255, 220, 90, 0.45)";
    ctx.beginPath(); ctx.arc(f.x, f.y, PIECE_R + 4, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#d9a428"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.arc(t.x, t.y, PIECE_R + 6, 0, Math.PI * 2); ctx.stroke();
  }

  // 合法着法提示(选中棋子时)
  if (selected != null && !gameOver) {
    const moves = legalMoves(game).filter(m => m.from === selected);
    for (const m of moves) {
      const t = displayPoint(m.to);
      if (m.capture) {
        ctx.strokeStyle = "#c0392b"; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.arc(t.x, t.y, PIECE_R + 7, 0, Math.PI * 2); ctx.stroke();
      } else {
        ctx.fillStyle = "rgba(0,0,0,0.20)";
        ctx.beginPath(); ctx.arc(t.x, t.y, 13, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  // 棋子
  const sheep = positions(game.sheep), wolves = positions(game.wolves);
  for (const p of sheep) drawPiece(p, SHEEP);
  for (const p of wolves) drawPiece(p, WOLF);

  // 选中圈
  if (selected != null) {
    const p = displayPoint(selected);
    ctx.strokeStyle = "#1f8fd0"; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(p.x, p.y, PIECE_R + 8, 0, Math.PI * 2); ctx.stroke();
  }
}

function drawPiece(p, type) {
  const { x, y } = displayPoint(p);
  if (type === WOLF) {
    const g = ctx.createRadialGradient(x - 8, y - 10, 6, x, y, PIECE_R);
    g.addColorStop(0, "#5a534c"); g.addColorStop(1, "#2c2722");
    ctx.fillStyle = g; ctx.strokeStyle = "#191512"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, PIECE_R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.font = `bold ${Math.round(PIECE_R * 0.9)}px 'Segoe UI', 'Microsoft YaHei', sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("狼", x, y + 1);
  } else {
    const g = ctx.createRadialGradient(x - 7, y - 9, 6, x, y, PIECE_R);
    g.addColorStop(0, "#ffffff"); g.addColorStop(1, "#e4dac4");
    ctx.fillStyle = g; ctx.strokeStyle = "#b7a98f"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, PIECE_R, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#6b5c47"; ctx.font = `bold ${Math.round(PIECE_R * 0.9)}px 'Segoe UI', 'Microsoft YaHei', sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("羊", x, y + 1);
  }
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// ---------- 输入 ----------
function canvasPos(evt) {
  const rect = canvas.getBoundingClientRect();
  return { x: (evt.clientX - rect.left) * (CSS_SIZE / rect.width), y: (evt.clientY - rect.top) * (CSS_SIZE / rect.height) };
}
function hitPoint(x, y) {
  for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
    const p = pt(r, c);
    if (Math.hypot(x - p.x, y - p.y) <= CELL * 0.5) return logicalFromDisplay(r, c);
  }
  return -1;
}

canvas.addEventListener("click", (evt) => {
  const { x, y } = canvasPos(evt);
  const p = hitPoint(x, y);
  if (onlineMode && (!onlineMyTurn || !onlineReady || onlineSending)) return;
  if (p < 0 || gameOver || thinking || humanSide === "spectator") return;
  if (game.turn !== humanPiece()) return;
  const own = pieceAt(p) === humanPiece();
  if (selected == null) { if (own) selected = p; }
  else {
    const moves = legalMoves(game).filter(m => m.from === selected);
    const hit = moves.find(m => m.to === p);
    if (hit) { selected = null; applyMove(hit, "human"); return; }
    selected = own ? p : null;
  }
  render();
});

// ---------- 游戏流程 ----------
function recordGame(result, extra) {
  if (onlineMode || !gameRecord.length) return Promise.resolve(null);
  const payload = Object.assign({ moves: gameRecord, result: result, human: humanSide !== "spectator" }, extra || {});
  return fetch("api/record_game", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).catch(() => {});
}

function endGameManually(res) {
  if (onlineMode || gameOver || !gameRecord.length) return;
  gameOver = true;
  result = res;  // 覆盖全局 result(输赢结果)
  // 标识投降方:输方=投降方
  let resigned = null;
  if (res !== DRAW) {
    const loserSide = res === WOLF_WIN ? SHEEP : WOLF;
    if (onlineMode) {
      // 联机模式:投降方=当前操作者(=onlineSide),输方=loserSide
      // 如果 loserSide 是 WOLF 而我是 W,说明我输了(我投降);如果 loserSide 是 WOLF 而我是 S,我赢了(对方输)
      const iLost = (loserSide === WOLF && onlineSide === "W") || (loserSide === SHEEP && onlineSide === "S");
      resigned = iLost ? onlineSide : (onlineSide === "W" ? "S" : "W");
    } else {
      const humanLost = (humanSide === "wolf" && loserSide === WOLF) || (humanSide === "sheep" && loserSide === SHEEP);
      if (humanSide === "spectator") resigned = null;
      else resigned = humanLost ? "human" : "ai";
    }
  }
  const names = { [WOLF_WIN]: '狼胜', [SHEEP_WIN]: '羊胜', [DRAW]: '和棋' };
  const label = names[res] || '?';
  const extra = onlineMode ? { manual: true, resigned: resigned, mode: "pvp" }
                           : { manual: true, resigned: resigned };
  recordGame(res, extra).then(() => {
    showToast('✅ 已记录本局 (' + label + (resigned ? ', ' + (resigned==='human'||resigned===onlineSide?'你':'对方')+'投降' : '') + ')');
  });
  render(); updateUI();
}

function showToast(msg) {
  const toast = document.createElement('div');
  toast.textContent = msg;
  Object.assign(toast.style, {
    position: 'fixed', top: '20px', left: '50%', transform: 'translateX(-50%)',
    background: '#2d6a4f', color: '#fff', padding: '12px 28px', borderRadius: '8px',
    fontSize: '16px', fontWeight: 'bold', zIndex: '9999', boxShadow: '0 4px 16px rgba(0,0,0,.3)',
    transition: 'opacity 0.4s', opacity: '1',
  });
  document.body.appendChild(toast);
  setTimeout(() => { toast.style.opacity = '0'; setTimeout(() => toast.remove(), 400); }, 2200);
}

// ---------- 联机双人 ----------
let onlineMode = false;
let onlineRoomId = null;
let onlineSide = null;
let onlineToken = null;
let onlineRole = null;
let onlinePollTimer = null;
let onlineLastMoveCount = 0;
let onlineMyTurn = false;
let onlineReady = false;
let onlineSending = false;
let onlineGeneration = 0;

function initOnlineMode() {
  const params = new URLSearchParams(window.location.search);
  const room = params.get("room");
  // Invitation identity takes precedence even if this browser was previously the host.
  if (room) return joinRoom(room, params.get("invite") || params.get("player"));
}

async function roomRequest(path, body) {
  const resp = await fetch("api/" + path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "房间请求失败");
  return data;
}

function setOnlineControls() {
  for (const id of ["sideSeg", "aiSeg", "endSeg"]) {
    $(id).querySelectorAll("button").forEach(b => { b.disabled = onlineMode; });
  }
  for (const id of ["btnRestart", "btnUndo", "btnEndGame", "btnFlip"]) {
    $(id).disabled = onlineMode;
  }
  document.querySelectorAll("#sideSeg .seg-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.side === humanSide);
  });
}

function enterRoom(roomId, data) {
  onlineRoomId = roomId;
  onlineSide = data.side;
  onlineToken = data.token;
  onlineRole = data.role;
  humanSide = onlineSide === "W" ? "wolf" : "sheep";
  boardFlipped = false;
  thinking = false;
  game = freshState();
  selected = null;
  const url = new URL(window.location.href);
  url.searchParams.set("room", roomId);
  url.searchParams.delete("invite");
  url.searchParams.set("player", data.token);
  url.searchParams.set("role", data.role);
  window.history.replaceState({}, "", url);
  const invite = new URL(url.href);
  invite.searchParams.delete("player");
  invite.searchParams.set("invite", data.invite_token);
  invite.searchParams.set("role", "guest");
  $("roomLinkInput").value = invite.href;
  $("roomLinkBox").style.display = "block";
  $("btnCreateRoom").style.display = "none";
  $("btnLeaveRoom").style.display = "inline-block";
  setOnlineControls();
  syncRoomState(data);
  startOnlinePoll();
}

async function createRoom() {
  if (onlineMode) return;
  onlineMode = true;
  const generation = ++onlineGeneration;
  cancelAi();
  setOnlineControls();
  try {
    const data = await roomRequest("create_room", {});
    if (generation !== onlineGeneration) return;
    enterRoom(data.room_id, data);
  } catch (e) {
    if (generation !== onlineGeneration) return;
    leaveRoom(); showToast(e.message);
  }
}

async function joinRoom(roomId, token) {
  onlineMode = true;
  const generation = ++onlineGeneration;
  cancelAi();
  setOnlineControls();
  try {
    const data = await roomRequest("room/" + encodeURIComponent(roomId) + "/join", {
      token,
    });
    if (generation !== onlineGeneration) return;
    enterRoom(roomId, data);
  } catch (e) {
    if (generation !== onlineGeneration) return;
    leaveRoom(); showToast(e.message);
  }
}

function leaveRoom() {
  ++onlineGeneration;
  onlineMode = false; onlineRoomId = null; onlineSide = null; onlineToken = null;
  onlineRole = null;
  onlineReady = false; onlineSending = false; onlineMyTurn = false;
  onlineLastMoveCount = 0;
  if (onlinePollTimer) { clearTimeout(onlinePollTimer); onlinePollTimer = null; }
  const url = new URL(window.location.href);
  url.searchParams.delete("room");
  for (const key of ["player", "invite", "role"]) url.searchParams.delete(key);
  window.history.replaceState({}, "", url);
  $("roomLinkBox").style.display = "none";
  $("roomStatus").textContent = "邀请朋友加入链接，即可 1v1 对弈";
  $("btnCreateRoom").style.display = "inline-block";
  $("btnLeaveRoom").style.display = "none";
  setOnlineControls();
  cancelAi(); restart();
}

function fetchRoomState(roomId = onlineRoomId) {
  return roomRequest("room/" + encodeURIComponent(roomId));
}

function syncRoomState(data) {
  if (!onlineMode || !data || data.ply < game.ply) return;
  const changed = data.ply !== game.ply;
  game = { wolves: data.wolves, sheep: data.sheep, turn: data.turn,
           ply: data.ply, history: (data.history || []).slice() };
  onlineLastMoveCount = data.move_count;
  onlineReady = !!(data.players.W && data.players.S);
  gameOver = data.over;
  result = data.result;
  onlineMyTurn = onlineReady && !gameOver && game.turn === humanPiece();
  if (changed || !onlineMyTurn) selected = null;
  moveLog = (data.moves || []).map(m => ({ ...m, side: m.turn,
    source: m.turn === humanPiece() ? "human" : "remote" }));
  gameRecord = []; undoStack = [];
  render(); updateUI();
}

function startOnlinePoll() {
  if (onlinePollTimer) clearTimeout(onlinePollTimer);
  const generation = onlineGeneration, roomId = onlineRoomId;
  const poll = async () => {
    try {
      const data = await fetchRoomState(roomId);
      if (generation !== onlineGeneration) return;
      syncRoomState(data);
    } catch (e) {
      if (generation !== onlineGeneration) return;
      onlineReady = false; onlineMyTurn = false;
      selected = null;
      $("roomStatus").textContent = "同步失败，正在重试：" + e.message;
      setTurnText("等待同步"); render();
    }
    if (generation === onlineGeneration) onlinePollTimer = setTimeout(poll, 800);
  };
  poll();
}

function captionForResult(r) {
  if (r === WOLF_WIN) return "🐺 狼胜!";
  if (r === SHEEP_WIN) return "🐑 羊胜!";
  return "🤝 和棋";
}

function applyMove(mv, source) {
  if (onlineMode) { sendRoomMove(mv.from, mv.to); return; }
  const mover = game.turn;
  undoStack.push({ state: cloneState(game), gameOver, result });
  gameRecord.push({ wolves: game.wolves, sheep: game.sheep, turn: game.turn, from: mv.from, to: mv.to });
  let w2, s2;
  if (game.turn === WOLF) [w2, s2] = applyWolfMove(game.wolves, game.sheep, mv.from, mv.to);
  else [w2, s2] = applySheepMove(game.wolves, game.sheep, mv.from, mv.to);
  game = { wolves: w2, sheep: s2, turn: 1 - game.turn, ply: game.ply + 1, history: game.history.concat(key(game.wolves, game.sheep, game.turn)) };
  moveLog.push({ from: mv.from, to: mv.to, capture: !!mv.capture, side: mover, source });
  const st = gameStatus(game);
  if (st.over) { gameOver = true; result = st.result; recordGame(st.result); }
  advance();
}

async function sendRoomMove(from, to) {
  if (!onlineMyTurn || onlineSending || !onlineReady) return false;
  const generation = onlineGeneration, roomId = onlineRoomId;
  onlineSending = true;
  selected = null;
  updateUI(); render();
  try {
    const data = await roomRequest("room/" + roomId + "/move", {
      token: onlineToken, from, to, ply: game.ply,
    });
    if (generation !== onlineGeneration) return false;
    syncRoomState(data);
    return true;
  } catch (e) {
    if (generation !== onlineGeneration) return false;
    showToast(e.message);
    // 请求可能已被服务器接收，重新获取权威棋盘；不在本地猜测落子结果。
    onlineReady = false; onlineMyTurn = false;
    try {
      const data = await fetchRoomState(roomId);
      if (generation === onlineGeneration) syncRoomState(data);
    } catch (_) {}
    return false;
  } finally {
    if (generation === onlineGeneration) {
      onlineSending = false;
      updateUI(); render();
    }
  }
}

function advance() {
  render(); updateUI();
  if (gameOver) return;
  if (needsAi()) scheduleAi();
  // 联机模式:若轮到我走且未终局,高亮合法走法
  if (onlineMode && !gameOver) {
    const myTurn = (game.turn === WOLF && onlineSide === "W") || (game.turn === SHEEP && onlineSide === "S");
    if (!myTurn) {
      setTurnText("对方思考中…");
      render();
    }
  }
}

function scheduleAi() {
  if (aiTimer) clearTimeout(aiTimer);
  const delay = humanSide === "spectator" ? 700 : 400;
  aiTimer = setTimeout(() => { aiTimer = null; doAiTurn(); }, delay);
}

async function aiMoveFromPython(state) {
  const resp = await fetch("api/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      wolves: state.wolves, sheep: state.sheep,
      turn: state.turn === WOLF ? "W" : "S",
      ply: state.ply, history: state.history, agent: aiAgent,
    }),
  });
  if (!resp.ok) {
    let msg = ""; try { const e = await resp.json(); msg = e.error || ""; } catch (_) {}
    throw new Error(msg || ("HTTP " + resp.status));
  }
  const data = await resp.json();
  if (data.noMove) return null;
  return { from: data.from, to: data.to, capture: !!data.capture };
}

function randomMove(state) {
  const moves = legalMoves(state);
  if (!moves.length) return null;
  return moves[Math.floor(Math.random() * moves.length)];
}

async function doAiTurn() {
  if (onlineMode || gameOver) return;
  const token = ++aiToken;
  thinking = true;
  setTurnText("思考中…");
  render();
  let mv = null, source = "js";
  try { mv = await aiMoveFromPython(game); source = "python"; aiOnline = true; }
  catch (_) { mv = randomMove(game); source = "js"; aiOnline = false; }
  if (token !== aiToken) return;
  thinking = false;
  // 防御:校验 AI 返回的着法确为合法,否则回退本地随机
  if (mv && !legalMoves(game).some(m => m.from === mv.from && m.to === mv.to)) {
    mv = randomMove(game); source = "js";
  }
  if (mv) applyMove(mv, source);
  else {
    const st = gameStatus(game);
    if (st.over) { gameOver = true; result = st.result; advance(); }
  }
}

function cancelAi() { aiToken++; thinking = false; if (aiTimer) { clearTimeout(aiTimer); aiTimer = null; } }

function restart() {
  if (onlineMode) return;
  cancelAi();
  game = freshState(); selected = null; gameOver = false; result = null;
  thinking = false; undoStack = []; moveLog = []; gameRecord = [];
  updateSideHint(); advance();
}

function revertPly() {
  if (!undoStack.length) return false;
  const snap = undoStack.pop();
  game = snap.state; gameOver = snap.gameOver; result = snap.result;
  selected = null; moveLog.pop(); gameRecord.pop();
  return true;
}

function undo() {
  if (onlineMode) return;
  if (thinking) return;
  cancelAi();
  if (humanSide === "spectator") { revertPly(); revertPly(); }
  else if (game.turn === humanPiece()) { revertPly(); revertPly(); } // 轮到你:撤掉 AI + 你上一手
  else { revertPly(); }                                            // 轮到 AI:只撤你上一手
  advance();
}

// ---------- UI 更新 ----------
const $ = (id) => document.getElementById(id);

function setTurnText(t) {
  const el = $("turnText");
  el.textContent = t;
  el.className = "turn " + (t === "狼" ? "wolf" : t === "羊" ? "sheep" : "wolf");
}
function updateUI() {
  setTurnText(game.turn === WOLF ? "狼" : "羊");
  $("sheepCount").textContent = popcount(game.sheep);
  $("wolfCount").textContent = popcount(game.wolves);
  $("plyCount").textContent = game.ply;
  const banner = $("resultBanner");
  if (gameOver) {
    banner.classList.remove("hidden");
    if (result === WOLF_WIN) { banner.textContent = "🐺 狼胜!"; banner.className = "result wolf"; }
    else if (result === SHEEP_WIN) { banner.textContent = "🐑 羊胜!"; banner.className = "result sheep"; }
    else { banner.textContent = "🤝 和棋"; banner.className = "result draw"; }
  } else {
    banner.classList.add("hidden");
    banner.className = "result hidden";
  }
  const agentName = aiAgent === "nn" ? "神经网络" : "随机";
  $("aiHint").textContent = aiOnline ? `AI 来源:Python(${agentName}智能体)` : "AI 来源:浏览器本地随机(未连接 Python 服务)";
  if (onlineMode) {
    const side = onlineSide === "W" ? "🐺 狼" : "🐑 羊";
    $("roomStatus").textContent = (onlineRole === "host" ? "邀请方" : "受邀方") + " · 随机分配：你执" + side +
      (onlineReady ? " · 对手已就位" : " · 等待对手加入或恢复同步…");
    setTurnText(gameOver ? "对局结束" : onlineSending ? "提交中…" :
      !onlineReady ? "等待对手 / 同步" : onlineMyTurn ? "轮到你走" : "等待对方走棋");
    $("sideHint").textContent = "你执" + side + "，双方视角相反，己方在下方。";
    $("aiHint").textContent = "双人对战 · 走子由服务器确认";
  }
  updateLog();
}

function updateLog() {
  const ol = $("moveLog");
  ol.innerHTML = "";
  moveLog.forEach((m, i) => {
    const li = document.createElement("li");
    const idx = document.createElement("span"); idx.className = "idx"; idx.textContent = (i + 1) + ".";
    const mv = document.createElement("span");
    mv.className = m.side === WOLF ? "mv-wolf" : "mv-sheep";
    mv.textContent = (m.side === WOLF ? "狼 " : "羊 ") + formatMove(m);
    if (m.capture) { const cap = document.createElement("span"); cap.className = "cap"; cap.textContent = "⚔"; mv.appendChild(cap); }
    li.appendChild(idx); li.appendChild(mv);
    if (m.source) { const src = document.createElement("span"); src.className = "src"; src.textContent = m.source === "python" ? "AI" : (m.source === "human" ? "你" : m.source === "remote" ? "对方" : "AI*"); li.appendChild(src); }
    ol.appendChild(li);
  });
  ol.scrollTop = ol.scrollHeight;
}

function updateSideHint() {
  $("sideHint").textContent =
    humanSide === "wolf" ? "你执狼,狼先手。" :
    humanSide === "sheep" ? "你执羊,AI(狼)先手。" :
    "观战模式:AI 对 AI。";
}

// ---------- 事件绑定 ----------
$("sideSeg").addEventListener("click", (e) => {
  if (onlineMode) return;
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  document.querySelectorAll("#sideSeg .seg-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  humanSide = btn.dataset.side;
  restart();
});
$("btnRestart").addEventListener("click", restart);
$("btnUndo").addEventListener("click", undo);
$("btnFlip").addEventListener("click", () => { boardFlipped = !boardFlipped; render(); });
$("aiSeg").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  document.querySelectorAll("#aiSeg .seg-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  aiAgent = btn.dataset.agent;
  $("aiAgentHint").textContent = aiAgent === "nn" ? "当前:神经网络(需已训练 model.pt)" : "当前:随机";
  updateUI();
});
// 结束对局:手动选结果并记录
let manualResult = null;
$("endSeg").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  document.querySelectorAll("#endSeg .seg-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  manualResult = parseInt(btn.dataset.result, 10);
});
$("btnEndGame").addEventListener("click", () => {
  if (manualResult === null) { alert("请先选择结果(狼胜/羊胜/和棋)"); return; }
  endGameManually(manualResult);
});
// 联机双人
$("btnCreateRoom").addEventListener("click", createRoom);
$("btnLeaveRoom").addEventListener("click", leaveRoom);
$("btnCopyLink").addEventListener("click", () => {
  const inp = $("roomLinkInput");
  inp.select(); inp.setSelectionRange(0, 99999);
  const copy = navigator.clipboard && window.isSecureContext
    ? navigator.clipboard.writeText(inp.value)
    : Promise.resolve().then(() => {
      if (!document.execCommand("copy")) throw new Error("请手动复制邀请链接");
    });
  copy.then(() => {
    const fb = $("copyFeedback"); fb.style.display = "inline";
    setTimeout(() => { fb.style.display = "none"; }, 1500);
  }).catch(() => showToast("请选中并手动复制邀请链接"));
});

// ---------- 启动 ----------
setupCanvas();
updateSideHint();
restart();
// 若 URL 带 ?room=xxx 则自动加入
initOnlineMode();
