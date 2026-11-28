#!/bin/bash
echo "=== 1. 项目目录 ==="
ls -d /root/project 2>/dev/null && echo "FOUND /root/project" || echo "NO /root/project"
echo
echo "=== 2. server.py 是否含 create_room 路由 ==="
if [ -f /root/project/server.py ]; then
  grep -n "create_room" /root/project/server.py || echo "server.py 中没有 create_room!"
else
  echo "server.py 不存在"
fi
echo
echo "=== 3. python 服务进程 ==="
ps aux | grep -E "server.py" | grep -v grep || echo "python server 未运行!"
echo
echo "=== 4. 本机直连 python 服务(绕过 nginx) ==="
echo -n "POST /api/create_room -> HTTP "
curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8000/api/create_room 2>&1
echo
echo -n "GET  /             -> HTTP "
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/ 2>&1
echo
echo
echo "=== 5. nginx 配置里的 proxy 段 ==="
grep -rn -A6 "proxy_pass" /etc/nginx/ /etc/nginx/conf.d/ 2>/dev/null | head -60 || echo "nginx 无 proxy_pass"
echo
echo "=== 6. 公网侧测试 ==="
echo -n "http://www.lovelly.online/api/create_room -> HTTP "
curl -s -o /dev/null -w "%{http_code}" -X POST http://www.lovelly.online/api/create_room 2>&1
echo
