"""统一响应模型。

所有接口返回 {code, message, data, sid}。data 内具体结构由各资源定义。
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel

from ..constants import CODE_SUCCESS


class ApiResponse(BaseModel):
    """统一响应包装。code=0 成功,非 0 错误。"""

    code: int = CODE_SUCCESS
    message: str = "success"
    data: Optional[Any] = None
    sid: str = ""
