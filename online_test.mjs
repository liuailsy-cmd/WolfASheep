// Run against a disposable local server: node online_test.mjs http://127.0.0.1:18001/
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const base = process.argv[2] || 'http://127.0.0.1:18001/';
const source = fs.readFileSync(new URL('./web/game.js', import.meta.url), 'utf8');
function client(url = base, storage = new Map()) {
  const nodes = new Map();
  const ctx = new Proxy({}, { get: (_, name) => name.startsWith('create')
    ? () => ({addColorStop() {}}) : () => {}, set: () => true });
  function element(id) {
    if (!nodes.has(id)) nodes.set(id, {
      style: {}, classList: {add() {}, remove() {}, toggle() {}},
      addEventListener() {}, appendChild() {}, remove() {},
      querySelectorAll: () => [], getContext: () => ctx,
      getBoundingClientRect: () => ({left: 0, top: 0, width: 600, height: 600}),
    });
    return nodes.get(id);
  }
  const window = {location: new URL(url), devicePixelRatio: 1};
  window.history = {replaceState: (_, __, next) => {window.location = new URL(next);}};
  const sandbox = {window, URL, URLSearchParams, console, setTimeout, clearTimeout,
    navigator: {}, alert() {},
    sessionStorage: {getItem: k => storage.get(k) || null, setItem: (k,v) => storage.set(k,v)},
    document: {getElementById: element, querySelectorAll: () => [],
      createElement: () => element(Math.random()), body: {appendChild() {}}},
    fetch: (path, options) => fetch(new URL(path, window.location), options),
  };
  vm.createContext(sandbox);
  const ready = vm.runInContext(source, sandbox);
  const run = code => vm.runInContext(code, sandbox);
  // Rendering already ran during startup; keep the assertions focused on game behavior.
  run('render = () => {}; showToast = () => {};');
  return {run, sandbox, storage, ready};
}

const inviter = client(), clients = [inviter];
try {
  await inviter.run('createRoom()');
  const room = inviter.run('onlineRoomId');
  assert.ok(room);
  const ownUrl = inviter.sandbox.window.location.href;
  const inviteUrl = inviter.sandbox.document.getElementById('roomLinkInput').value;
  assert.equal(new URL(ownUrl).searchParams.get('role'), 'host');
  assert.equal(new URL(inviteUrl).searchParams.get('role'), 'guest');
  assert.equal(new URL(inviteUrl).searchParams.has('player'), false);
  assert.notEqual(new URL(ownUrl).searchParams.get('player'), new URL(inviteUrl).searchParams.get('invite'));
  assert.equal(inviter.run('onlineReady'), false);
  // Simulate an invitation opened in a tab with the creator's copied storage.
  inviter.storage.set('wolf-sheep-room:' + room, inviter.run('onlineToken'));
  const invited = client(inviteUrl, inviter.storage); clients.push(invited);
  await invited.ready;
  assert.equal(invited.run('onlineRole'), 'guest');
  assert.notEqual(inviter.run('onlineSide'), invited.run('onlineSide'));
  await inviter.run('fetchRoomState().then(syncRoomState)');
  const host = inviter.run('onlineSide') === 'W' ? inviter : invited;
  const guest = host === inviter ? invited : inviter;
  assert.equal(host.run('onlineMyTurn'), true);
  assert.equal(guest.run('onlineMyTurn'), false);
  assert.equal(host.run('flipped()'), true);
  assert.equal(guest.run('flipped()'), false);
  for (let p = 0; p < 25; p++) {
    const h = host.run(`displayRowCol(${p})`), g = guest.run(`displayRowCol(${p})`);
    assert.equal(h.r + g.r, 4); assert.equal(h.c + g.c, 4);
    for (const c of [host, guest]) {
      assert.equal(c.run(`{ const p = displayPoint(${p}); hitPoint(p.x, p.y); }`), p);
    }
  }
  // Same-version polling must preserve the currently selected piece.
  await host.run('selected = 2; fetchRoomState().then(syncRoomState)');
  assert.equal(host.run('selected'), 2);
  assert.equal(await guest.run('sendRoomMove(10, 5)'), false);
  // Hold the response: the board must remain unchanged until server confirmation.
  const originalFetch = host.sandbox.fetch;
  let release;
  host.sandbox.fetch = (path, options) => path.endsWith('/move')
    ? new Promise(resolve => { release = () => resolve(originalFetch(path, options)); })
    : originalFetch(path, options);
  const pending = host.run('sendRoomMove(2, 12)');
  assert.equal(host.run('game.ply'), 0);
  assert.equal(await host.run('sendRoomMove(2, 12)'), false);
  release(); assert.equal(await pending, true);
  host.sandbox.fetch = originalFetch;
  await guest.run('fetchRoomState().then(syncRoomState)');
  assert.equal(guest.run('onlineMyTurn'), true);
  assert.equal(host.run('onlineMyTurn'), false);
  assert.equal(await guest.run('{ const m = legalMoves(game)[0]; sendRoomMove(m.from, m.to); }'), true);
  await host.run('fetchRoomState().then(syncRoomState)');
  assert.equal(host.run('game.ply'), 2);
  assert.equal(host.run('moveLog.length'), 2);
  assert.equal(host.run('game.history.length'), 2);
  assert.equal(await host.run('sendRoomMove(0, 24)'), false);
  assert.equal(host.run('game.ply'), 2);
  assert.equal(host.run('onlineMyTurn'), true);
  host.run('syncRoomState({ply: 0})');
  assert.equal(host.run('game.ply'), 2);
  host.run('restart(); undo(); endGameManually(1);');
  assert.equal(host.run('game.ply'), 2);
  const third = client(); clients.push(third);
  await third.run(`joinRoom(${JSON.stringify(room)}, "fake")`);
  assert.equal(third.run('onlineMode'), false);
  // Both identity URLs restore the original side in a fresh browser without storage.
  for (const original of [inviter, invited]) {
    const restored = client(original.sandbox.window.location.href); clients.push(restored);
    await restored.ready;
    assert.equal(restored.run('onlineSide'), original.run('onlineSide'));
    assert.equal(restored.run('onlineToken'), original.run('onlineToken'));
    assert.equal(restored.run('game.ply'), 2);
  }
  console.log('PASS: distinct identity URLs, random sides, copied storage isolation, opposite views/clicks, alternating moves, pending submission, polling, reconnect and invalid identity rejection');
} finally {
  for (const c of clients) c.run('leaveRoom(); cancelAi();');
}
