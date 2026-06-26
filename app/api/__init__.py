"""api 包:路由层。register_routers 统一注册所有资源路由。"""
from __future__ import annotations

from fastapi import FastAPI


def register_routers(app: FastAPI) -> None:
    from .health import router as health_router
    from .search import router as search_router

    app.include_router(health_router)
    app.include_router(search_router, prefix="/api")
