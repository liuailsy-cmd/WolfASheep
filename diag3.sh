#!/bin/bash
echo "==== nginx -T 活动配置(含 server 块) ===="
nginx -T 2>/dev/null | awk '/server_name.*lovelly/,/^    }/' | head -40
echo
echo "==== 8000 应用健康检查 ===="
echo -n "POST /api/create_room -> "; curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8000/api/create_room; echo
echo -n "GET / -> "; curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/; echo
echo -n "GET /web/game.js -> "; curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/web/game.js; echo
echo "  game.js 首行: $(curl -s http://127.0.0.1:8000/web/game.js | head -1)"
echo
echo "==== 8000 应用目录内容 ===="
ls -la /root/project/wolf-sheep/web/ 2>/dev/null | head
echo
echo "==== nginx 服务状态 ===="
systemctl is-active nginx 2>/dev/null; ps aux | grep -E 'nginx: master' | grep -v grep | head -1
echo
echo "==== /usr/share/nginx/mysite 是否真有前端 ===="
ls -la /usr/share/nginx/mysite/ 2>/dev/null | head
