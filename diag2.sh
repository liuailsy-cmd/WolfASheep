#!/bin/bash
echo "=== 监听端口 8000/8001 ==="
ss -tlnp 2>/dev/null | grep -E ':8000|:8001' || echo "无 8000/8001 监听"
echo
echo "=== 各端口对应的 server.py 进程 ==="
ps aux | grep -E "server.py|python" | grep -v grep
echo
echo "=== 全盘找 server.py ==="
find / -maxdepth 4 -name "server.py" -not -path "*/site-packages/*" 2>/dev/null
echo
echo "=== nginx 完整 location 块 ==="
grep -nE "location |proxy_pass|root |server_name|listen " /etc/nginx/nginx.conf 2>/dev/null
echo
echo "=== nginx sites 目录 ==="
ls -la /etc/nginx/conf.d/ 2>/dev/null
for f in /etc/nginx/conf.d/*.conf; do echo "--- $f ---"; cat "$f" 2>/dev/null; done
echo
echo "=== 8000 端口应用目录确认(CWD) ==="
APP8000=$(ls -l /proc/$(ss -tlnp 2>/dev/null | grep :8000 | grep -oP 'pid=\K[0-9]+' | head -1)/cwd 2>/dev/null)
echo "8000 cwd: $APP8000"
APP8001=$(ls -l /proc/$(ss -tlnp 2>/dev/null | grep :8001 | grep -oP 'pid=\K[0-9]+' | head -1)/cwd 2>/dev/null)
echo "8001 cwd: $APP8001"
