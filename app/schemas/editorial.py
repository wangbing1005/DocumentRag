"""编研 / 导入 请求模型。"""
from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


class OutlineRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    filters: Optional[Dict] = None


class ReportRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    outline: Dict
    total_words: int = Field(5000, ge=500, le=50000)
    filters: Optional[Dict] = None


class IngestRequest(BaseModel):
    path: Optional[str] = None
