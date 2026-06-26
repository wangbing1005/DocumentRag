"""QA / 检索 请求与数据模型。"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class QARequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(None, ge=1, le=50)
    filters: Optional[Dict] = None


class SourceItem(BaseModel):
    doc_id: str
    title: str
    date: str


class QAData(BaseModel):
    answer: str
    sources: List[SourceItem]


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: Optional[int] = Field(None, ge=1, le=50)
    filters: Optional[Dict] = None


class DocumentItem(BaseModel):
    doc_id: str
    title: str
    content: str
    date: str


class RetrieveData(BaseModel):
    documents: List[DocumentItem]
