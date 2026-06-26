"""Agent 状态定义"""
from typing import List, Dict, Optional
from pydantic import BaseModel


class ArchiveDocument(BaseModel):
    """档案文档结构"""
    doc_id: str  # 档号
    title: str   # 题名
    content: str # 正文内容
    date: str    # 成文时间


class RetrievalState(BaseModel):
    """检索状态机状态"""
    query: str                               # 原始查询
    rewritten_query: Optional[str] = None    # 改写后查询
    keywords: List[str] = []                 # 提取的关键词
    filters: Dict = {}                       # 过滤条件
    documents: List[ArchiveDocument] = []    # 检索结果
    answer: Optional[str] = None             # 生成的答案
    error: Optional[str] = None              # 错误信息
    tool_trace: List[Dict] = []              # 工具调用追踪