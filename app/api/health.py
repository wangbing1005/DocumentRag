"""健康检查路由(无需鉴权)。"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from .. import db
from ..config import AppConfig
from ..lib.response import success
from .deps import get_config_dep

router = APIRouter()


@router.get("/health")
def health(config: AppConfig = Depends(get_config_dep)):
    return success(data={"status": "ok", "seekdb": db.ping(config.seekdb)})
