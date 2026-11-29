"""HTTP 适配层：解析请求、分发对局用例、输出 JSON 及托管静态资源。"""
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ai.agents import AGENTS
from .errors import GameError
from .repository import GameRepository
from .service import GameService

MIME = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png'}


class Handler(BaseHTTPRequestHandler):
    """将 HTTP 协议映射为 GameService；不实现棋规或文件存储。"""

    def log_message(self, fmt, *args):
        """通过标准日志输出访问记录，避免与服务启动信息混杂。"""
        logging.getLogger('http').info(fmt, *args)

    def respond(self, status, data):
        """统一 JSON 编码、长度和缓存策略。"""
        self.send_bytes(status, json.dumps(data, ensure_ascii=False).encode(),
                        'application/json; charset=utf-8')

    def send_bytes(self, status, data, content_type):
        """输出完整响应；静态资源和 API 共享协议细节。"""
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def read_body(self):
        """限制请求大小并校验 JSON 对象，错误统一交给响应边界。"""
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 <= length <= 16384:
                raise GameError('请求体过大或长度无效', 413)
            body = json.loads(self.rfile.read(length) or b'{}')
            if not isinstance(body, dict):
                raise ValueError()
            return body
        except (ValueError, UnicodeError) as exc:
            raise GameError('请求必须是有效 JSON 对象') from exc

    def do_GET(self):
        """读取智能体、持久化对局，或站点静态资源。"""
        self.handle_request('GET')

    def do_POST(self):
        """创建对局或提交一条带版本号的对局命令。"""
        self.handle_request('POST')

    def handle_request(self, method):
        """统一错误边界，避免业务异常断开连接或泄露内部路径。"""
        try:
            path = unquote(urlsplit(self.path).path)
            if path.startswith('/api/'):
                result = self.route(method, path, self.read_body() if method == 'POST' else {})
                self.respond(200, result)
            elif method == 'GET':
                self.serve_static(path)
            else:
                raise GameError('接口不存在', 404)
        except GameError as exc:
            self.respond(exc.status, {'error': str(exc)})
        except Exception:
            logging.exception('Request failed')
            self.respond(500, {'error': '服务暂不可用，请稍后重试'})

    def route(self, method, path, body):
        """显式 API 路由；旧联机和任意局面上报接口均不再开放。"""
        service = self.server.service
        if method == 'GET' and path == '/api/agents':
            return {'agents': list(AGENTS)}
        if method == 'POST' and path == '/api/games':
            return service.create(body.get('side', 'wolf'), body.get('agent', 'nn'))
        parts = path.strip('/').split('/')
        if len(parts) == 3 and parts[:2] == ['api', 'games'] and method == 'GET':
            return service.get(parts[2])
        if (len(parts) == 4 and parts[:2] == ['api', 'games'] and method == 'POST'
                and parts[3] in ('move', 'ai', 'undo', 'finish')):
            return service.execute(parts[2], parts[3], body)
        raise GameError('接口不存在', 404)

    def serve_static(self, path):
        """限制在 web 根目录内，阻止路径穿越及非公开文件访问。"""
        root = self.server.web_root
        target = (root / ('index.html' if path == '/' else path.lstrip('/'))).resolve()
        if root not in target.parents or target.suffix not in MIME:
            raise GameError('资源不存在', 404)
        if not target.is_file():
            raise GameError('资源不存在', 404)
        self.send_bytes(200, target.read_bytes(), MIME[target.suffix])


def create_server(host='127.0.0.1', port=8000, data_dir=None):
    """组装仓库、业务服务和 HTTP，允许测试注入临时目录与随机端口。"""
    root = Path(__file__).resolve().parent.parent
    repository = GameRepository(data_dir or root / 'rl' / 'data')
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.service = GameService(repository)
    httpd.web_root = (root / 'web').resolve()
    return httpd
