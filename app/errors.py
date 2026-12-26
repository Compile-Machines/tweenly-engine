from __future__ import annotations


class ApiError(Exception):
    """Becomes {"error": {"code": ..., "message": ...}}, the shape the Tweenly cloud API uses too."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
