"""应用启动入口；业务与 HTTP 实现在 backend/，用法：python server.py [端口]。"""
import argparse
import logging
import os
from backend.http import create_server


def main():
    """解析运行参数并管理 HTTP 服务的启动、退出和连接清理。"""
    parser = argparse.ArgumentParser(description='狼吃羊棋人机对弈服务')
    parser.add_argument('port', type=int, nargs='?', default=8000)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--data-dir', default=os.environ.get('WS_DATA_DIR'))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    httpd = create_server(args.host, args.port, args.data_dir)
    logging.info('游戏服务：http://%s:%s/', args.host, httpd.server_port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logging.info('服务停止')
    finally:
        httpd.server_close()


if __name__ == '__main__':
    main()
