"""应用装配:create_app 组装 FastAPI(配置/路由/异常/中间件)。"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI

from ..config import AppConfig, get_config
from ..lib.logging import setup_logging
from .exceptions import register_exception_handlers


def create_app(config: Optional[AppConfig] = None) -> FastAPI:
    config = config or get_config()
    setup_logging(config.log_level, config.log_dir, config.log_backup_days)

    app = FastAPI(title="DocumentRag API", version="0.1.0")
    app.state.config = config

    register_exception_handlers(app)

    from ..api import register_routers
    register_routers(app)

    return app
