#!/bin/bash
echo "==== 公网端到端测试 ===="
echo -n "GET  /                 -> "; curl -s -o /dev/null -w "%{http_code}" http://www.lovelly.online/
echo
echo -n "GET  /game.js          -> "; curl -s -o /dev/null -w "%{http_code}" http://www.lovelly.online/game.js
echo
echo -n "GET  /api/agents       -> "; curl -s -w " %{http_code}" http://www.lovelly.online/api/agents
echo
echo -n "POST /api/create_room  -> "; curl -s -w " %{http_code}" -X POST http://www.lovelly.online/api/create_room
echo

echo "==== 创建房间并走一步 ===="
ROOM=$(curl -s -X POST http://www.lovelly.online/api/create_room | python3 -c 'import sys,json; print(json.load(sys.stdin)["room_id"])' 2>/dev/null)
echo "room_id=$ROOM"
if [ -n "$ROOM" ]; then
  echo -n "GET /api/room/$ROOM -> "; curl -s -w " %{http_code}" http://www.lovelly.online/api/room/$ROOM
echo
  echo -n "狼走 1->6: "; curl -s -w " %{http_code}" -X POST -H 'Content-Type: application/json' -d '{"side":"W","from":1,"to":6}' http://www.lovelly.online/api/room/$ROOM/move
echo
fi

echo
echo "==== 服务器 game.js 是否已无递归 bug ===="
if curl -s http://www.lovelly.online/game.js | grep -q "_needsAi = needsAi"; then
  echo "!! 仍存在 const _needsAi = needsAi(递归bug)!!"
else
  echo "OK: 无 _needsAi = needsAi 递归绑定"
fi
if curl -s http://www.lovelly.online/game.js | grep -q "function needsAi() { if (onlineMode)"; then
  echo "OK: needsAi 含 onlineMode 守卫"
else
  echo "!! needsAi 缺 onlineMode 守卫"
fi
