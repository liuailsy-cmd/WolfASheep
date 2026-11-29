/** 前端回归：实际 HTTP 客户端、纯渲染视角和控制器点击流程。 */
import assert from 'node:assert/strict';
import {GameApi} from '../web/api.js';
import {createBoard} from '../web/board.js';

const base = process.argv[2] || 'http://127.0.0.1:18003/';
// 浏览器 fetch 要求 Window 接收者；Node 原生 fetch 不校验，因此显式回归此约束。
const nativeFetch = globalThis.fetch;
globalThis.fetch = function (url, options) {
  assert.equal(this, globalThis, 'fetch 必须保留浏览器全局接收者');
  return nativeFetch(url, options);
};
const nodes = new Map();
const context = new Proxy({}, {get: (_, key) => key.startsWith('create')
  ? () => ({addColorStop() {}}) : () => {}, set: () => true});
/** 提供轻量 DOM，仅替代渲染目标，游戏命令仍走真实服务端。 */
function node(id) {
  if (!nodes.has(id)) nodes.set(id, {
    listeners: {}, dataset: {}, style: {}, classList: {add() {}, remove() {}, toggle() {}},
    addEventListener(event, fn) {this.listeners[event] = fn;},
    appendChild() {}, replaceChildren() {}, querySelectorAll: () => [],
    getContext: () => context,
    getBoundingClientRect: () => ({left:0, top:0, width:600, height:600}),
  });
  return nodes.get(id);
}
/** 等待异步 UI 网络流程结束，超时即标记失败。 */
async function until(predicate) {
  for (let i=0; i<150; i++) {
    if (predicate()) return;
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  throw new Error('等待 UI 更新超时');
}

const api = new GameApi(new URL('api/games', base));
let game = await api.create('wolf', 'random');
assert.equal(game.counts.sheep, 15);
game = await api.command(game, 'move', {from:2, to:12, wolves:0, sheep:0});
assert.equal(game.counts.wolf, 3);
assert.equal(game.counts.sheep, 14);
game = await api.command(game, 'ai');
assert.equal(game.ply, 2);
game = await api.command(game, 'undo');
assert.equal(game.ply, 0);
const requestApi = new GameApi('https://example.test/game/api/games', async (url, options) => {
  assert.equal(JSON.parse(options.body).version, game.version);
  assert.ok(url.endsWith('/move'));
  return {ok:true, json:async () => game};
});
await requestApi.command(game, 'move', {from:2,to:12});

globalThis.window = {location:new URL(base), devicePixelRatio:1};
const view = createBoard(node('test-board'), () => {});
for (const flip of [false, true]) {
  view.draw(game, null, flip);
  for (let p=0;p<25;p++) {
    const point = view.displayPoint(p);
    assert.equal(view.hitPoint(point.x, point.y),p);
  }
}
// 恢复真实 random 对局，避免依赖模型和默认智能体设置。
const storage = new Map([['wolf-sheep-game', game.id]]);
globalThis.sessionStorage = {getItem:k=>storage.get(k), setItem:(k,v)=>storage.set(k,v)};
globalThis.document = {getElementById:node, createElement:()=>node(Symbol()),};
await import('../web/game.js');
await until(() => node('plyCount').textContent === 0 && !node('btnRestart').disabled);
const board = node('board');
// 狼方视角旋转 180 度，C5 -> C3。前端只能提交服务端提供的合法落点。
board.listeners.click({clientX:300, clientY:524});
board.listeners.click({clientX:300, clientY:300});
await until(() => node('plyCount').textContent === 2 && !node('btnRestart').disabled);
node('btnUndo').listeners.click();
await until(() => node('plyCount').textContent === 0 && !node('btnRestart').disabled);
// 全新浏览器没有已保存的对局时，也必须主动创建并显示初局。
const previousId = storage.get('wolf-sheep-game');
storage.clear();
await import('../web/game.js?cold-start=1');
await until(() => storage.get('wolf-sheep-game') &&
  storage.get('wolf-sheep-game') !== previousId && !node('btnRestart').disabled);
assert.equal(node('wolfCount').textContent, 3);
assert.equal(node('sheepCount').textContent, 15);
console.log('PASS: API authority, round/undo, board rotation, controller clicks and cold startup');
