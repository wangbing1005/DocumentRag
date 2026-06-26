"""检索请求模型。"""
from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=50)
    filters: Optional[Dict] = None
    stream: bool = Field(False, description="true=流式逐批返回(SSE);false=同步一次返回")


class BreadthRequest(BaseModel):
    """调试:仅广度检索。"""

    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=50)
    filters: Optional[Dict] = None


class DepthRequest(BaseModel):
    """调试:仅深度检索。"""

    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=50)
    filters: Optional[Dict] = None
