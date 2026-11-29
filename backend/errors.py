"""统一的业务错误，供 HTTP 层转换为明确的状态码。"""


class GameError(Exception):
    """带有 HTTP 状态码的预期业务错误。"""

    def __init__(self, message, status=400):
        """保存面向用户的错误信息及响应状态。"""
        super().__init__(message)
        self.status = status
