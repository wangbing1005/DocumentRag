"""统一响应包装:所有接口返回 {code, message, data, sid}。

code=0 表示成功,非 0 表示错误。sid 为本次请求的追踪 id。
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from ..constants import CODE_ERROR, CODE_SUCCESS


def new_sid() -> str:
    return uuid.uuid4().hex


def success(data: Any = None, message: str = "success", sid: Optional[str] = None) -> dict:
    return {
        "code": CODE_SUCCESS,
        "message": message,
        "data": data,
        "sid": sid or new_sid(),
    }


def error(message: str, code: int = CODE_ERROR, data: Any = None,
          sid: Optional[str] = None) -> dict:
    return {
        "code": code,
        "message": message,
        "data": data,
        "sid": sid or new_sid(),
    }
