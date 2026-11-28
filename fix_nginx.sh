#!/bin/bash
set -e
CFG=/etc/nginx/nginx.conf

echo "=== 备份 ==="
cp "$CFG" "$CFG.bak.$(date +%s)"
echo "已备份"

echo "=== 修改 8001 -> 8000 ==="
# 只改 lovelly 块的 proxy_pass(全文件唯一 8001 引用)
sed -i 's|http://127.0.0.1:8001|http://127.0.0.1:8000|' "$CFG"
echo "替换完成, 校验 proxy_pass 行:"
grep -n 'proxy_pass' "$CFG"

echo "=== nginx -t 校验 ==="
nginx -t

echo "=== 重载 ==="
nginx -s reload
echo "已 reload"

echo "=== 公网测试 ==="
sleep 1
echo -n "POST /api/create_room -> HTTP "
curl -s -o /dev/null -w "%{http_code}" -X POST http://www.lovelly.online/api/create_room
echo
echo -n "GET  / (前端)        -> HTTP "
curl -s -o /dev/null -w "%{http_code}" http://www.lovelly.online/
echo
echo -n "GET  /game.js        -> HTTP "
curl -s -o /dev/null -w "%{http_code}" http://www.lovelly.online/game.js
echo
