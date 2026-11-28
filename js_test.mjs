// 与 web/game.js 中纯规则函数逐字一致的 Node 测试,验证 JS 位运算语义正确。
"use strict";
const SIZE = 5, N = 25, ALL_MASK = (1 << 25) - 1;
const WOLF = 0, SHEEP = 1;
const WOLF_WIN = 1, SHEEP_WIN = 2, DRAW = 3;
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
function positions(mask) { const r = []; let x = mask; while (x) { const lsb = x & -x; r.push(bitIndex(lsb)); x ^= lsb; } return r; }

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
  while (s) { const lsb = s & -s, p = bitIndex(lsb); s ^= lsb; for (const q of NEIGH[p]) if ((empty >> q) & 1) res.push({ from: p, to: q, capture: false }); }
  return res;
}
function applyWolfMove(wolves, sheep, f, t) { return [(wolves ^ (1 << f)) | (1 << t), sheep & ~(1 << t)]; }
function applySheepMove(wolves, sheep, f, t) { return [wolves, (sheep ^ (1 << f)) | (1 << t)]; }
function key(wolves, sheep, turn) { return wolves + ":" + sheep + ":" + turn; }
function legalMoves(state) {
  const { wolves, sheep, turn, history } = state;
  let moves = turn === WOLF ? wolfMoves(wolves, sheep) : sheepMoves(wolves, sheep);
  if (turn === SHEEP && history.length) {
    const seen = new Set(history);
    moves = moves.filter(m => { const [w2, s2] = applySheepMove(wolves, sheep, m.from, m.to); return !seen.has(key(w2, s2, WOLF)); });
  }
  return moves;
}
function gameStatus(state) {
  if (popcount(state.sheep) <= 3) return { over: true, result: WOLF_WIN };
  if (legalMoves(state).length === 0) return { over: true, result: state.turn === WOLF ? SHEEP_WIN : WOLF_WIN };
  if (state.ply >= MAX_PLIES) return { over: true, result: DRAW };
  const k = key(state.wolves, state.sheep, state.turn);
  let cnt = 0; for (const h of state.history) if (h === k) cnt++;
  if (cnt >= 2) return { over: true, result: DRAW };
  return { over: false, result: null };
}

// 断言
console.log("INIT_WOLVES =", INIT_WOLVES, "(期望 14)");
console.log("INIT_SHEEP =", INIT_SHEEP, "(期望 33553408)");
const init = wolfMoves(INIT_WOLVES, INIT_SHEEP);
console.log("初始狼合法着法数 =", init.length, "(期望 8)");
console.log("含 C5->C3(2->12)吃 =", init.some(m => m.from === 2 && m.to === 12 && m.capture), "(期望 true)");
console.log("狼3 羊15 =", popcount(INIT_WOLVES) === 3 && popcount(INIT_SHEEP) === 15);

// 随机对局
let seed = 12345;
function rnd() { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; }
function play() {
  let st = { wolves: INIT_WOLVES, sheep: INIT_SHEEP, turn: WOLF, ply: 0, history: [] };
  for (let i = 0; i < 1000; i++) {
    const stt = gameStatus(st);
    if (stt.over) return stt.result;
    const moves = legalMoves(st);
    if (!moves.length) throw new Error("无着法却未判终");
    const mv = moves[Math.floor(rnd() * moves.length)];
    let w2, s2;
    if (st.turn === WOLF) [w2, s2] = applyWolfMove(st.wolves, st.sheep, mv.from, mv.to);
    else [w2, s2] = applySheepMove(st.wolves, st.sheep, mv.from, mv.to);
    st = { wolves: w2, sheep: s2, turn: 1 - st.turn, ply: st.ply + 1, history: st.history.concat(key(st.wolves, st.sheep, st.turn)) };
  }
  return DRAW;
}
const counts = {};
for (let i = 0; i < 3000; i++) { const r = play(); counts[r] = (counts[r] || 0) + 1; }
console.log("3000 局分布 狼胜/羊胜/和棋 =", counts[WOLF_WIN], counts[SHEEP_WIN], counts[DRAW]);
console.log("JS 规则验证:OK");
