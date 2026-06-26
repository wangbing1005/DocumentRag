"""API_KEY Bearer 鉴权依赖。"""
from __future__ import annotations

from fastapi import Header, HTTPException

from ..config import AppConfig


def make_auth_dependency(config: AppConfig):
    """生成一个鉴权依赖:校验 Authorization: Bearer <API_KEY>。"""

    def require_auth(authorization: str = Header(None)) -> None:
        expected = f"Bearer {config.api.api_key}"
        if not authorization or authorization != expected:
            raise HTTPException(status_code=401, detail="未授权:缺少或错误的 API Key")

    return require_auth
