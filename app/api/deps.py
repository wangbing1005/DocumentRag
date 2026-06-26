"""路由共享依赖:从 app.state 取 config / services,以及鉴权。"""
from __future__ import annotations

from fastapi import Depends, Header, HTTPException, Request

from ..config import AppConfig


def get_config_dep(request: Request) -> AppConfig:
    return request.app.state.config


def require_auth(request: Request, authorization: str = Header(None)) -> None:
    """校验 Authorization: Bearer <API_KEY>(API_KEY 来自 app.state.config)。"""
    config: AppConfig = request.app.state.config
    expected = f"Bearer {config.api.api_key}"
    if not authorization or authorization != expected:
        raise HTTPException(status_code=401, detail="未授权:缺少或错误的 API Key")
