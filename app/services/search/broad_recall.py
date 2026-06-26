"""广泛召回模块：一次性召回所有相关档案（大 batch）。

职责：
- 混合检索（全文 + 向量 + 关键词）并行召回
- 根据意图类型调整召回数量（simple=100, 复杂意图=200）
- 合并去重，但不重排（重排留给后续 rerank_group 阶段）
- 返回召回档案池，包含各个维度的信息（模糊、未分类）

设计原则：
- 宽召回：top_k 大，覆盖多个维度
- 不过早过滤：保留所有可能相关的档案
- 性能优先：避免过度召回（上限 200）
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from ...config import AppConfig, get_config
from ...models import ArchiveDocument, SearchPlan
from .breadth import BreadthSearcher

logger = logging.getLogger("documentrag.services.search.broad_recall")


class BroadRecallService:
    """广泛召回服务：混合检索大 batch 召回。"""

    def __init__(self, config: Optional[AppConfig] = None):
        """初始化。

        Args:
            config: 应用配置
        """
        self.config = config or get_config()
        self.breadth_searcher = BreadthSearcher(config)

    def recall(
        self,
        query: str,
        intent: str,
        plan: Optional[SearchPlan] = None,
        filters: Optional[Dict] = None,
    ) -> List[ArchiveDocument]:
        """广泛召回：根据意图类型调整召回数量。

        Args:
            query: 用户查询
            intent: 意图类型（simple/serial/parallel/multi）
            plan: 检索计划（包含 keywords/rewrites/filters），可选
            filters: 过滤条件，可选

        Returns:
            召回的档案列表（100-200 条）

        召回策略：
        - simple: top_k=100（单一问题，覆盖度适中）
        - serial/parallel/multi: top_k=200（复杂意图，需要更多覆盖）
        - 使用现有的 BreadthSearcher 混合检索能力
        - 多查询扩展（原查询 + rewrites）提高召回率
        """
        # 根据意图调整召回数量
        if intent == "simple":
            top_k = 100
        else:
            top_k = 200

        logger.info(f"广泛召回开始: query='{query}', intent={intent}, top_k={top_k}")

        # 构造检索计划（如果没有提供）
        if plan is None:
            # 用分词后的关键词，而非整句；整句 LIKE 永远命中不了（如"查扈万泰的信息"）
            from .intent import fallback_keywords
            plan = SearchPlan(
                intent=intent,
                keywords=fallback_keywords(query) or [query],
                rewrites=[],
                filters=filters or {},
            )
        else:
            # 合并 filters
            if filters:
                plan.filters.update(filters)

        # 调用 BreadthSearcher 执行混合检索
        # BreadthSearcher.search 会：
        # 1. 对原查询 + rewrites 各执行一次混合 SQL
        # 2. 合并去重
        # 3. 融合重排（全文 + 向量 + 关键词）
        # 4. 返回 top_k 条
        docs = self.breadth_searcher.search(
            plan=plan,
            query=query,
            top_k=top_k,
        )

        logger.info(f"广泛召回完成: 召回 {len(docs)} 条档案")

        return docs

    def recall_with_expansion(
        self,
        query: str,
        intent: str,
        rewrites: List[str],
        filters: Optional[Dict] = None,
    ) -> List[ArchiveDocument]:
        """广泛召回（带查询扩展）。

        Args:
            query: 用户原始查询
            intent: 意图类型
            rewrites: 查询改写列表（同义词、相关查询）
            filters: 过滤条件

        Returns:
            召回的档案列表

        适用场景：
        - 预处理阶段已生成查询改写
        - 需要提高召回率（多个相关查询并行检索）
        """
        plan = SearchPlan(
            intent=intent,
            keywords=[query] + rewrites,
            rewrites=rewrites,
            filters=filters or {},
        )

        return self.recall(
            query=query,
            intent=intent,
            plan=plan,
            filters=filters,
        )

    def recall_multi_queries(
        self,
        queries: List[str],
        intent: str,
        filters: Optional[Dict] = None,
    ) -> List[ArchiveDocument]:
        """多查询并行召回（用于 parallel 意图等场景）。

        Args:
            queries: 多个查询（如 ["小李", "小王"]）
            intent: 意图类型
            filters: 过滤条件

        Returns:
            合并去重后的档案列表

        说明：
        - 每个查询独立召回
        - 最后合并去重（按 doc_id）
        - 总数量不超过 top_k * len(queries)
        """
        if not queries:
            return []

        logger.info(f"多查询并行召回: {len(queries)} 个查询")

        all_docs: Dict[str, ArchiveDocument] = {}  # doc_id -> doc

        for q in queries:
            docs = self.recall(query=q, intent=intent, filters=filters)
            for doc in docs:
                if doc.doc_id not in all_docs:
                    all_docs[doc.doc_id] = doc
                else:
                    # 合并 score（取更高的）
                    all_docs[doc.doc_id].score = max(
                        all_docs[doc.doc_id].score,
                        doc.score
                    )

        result = list(all_docs.values())
        logger.info(f"多查询召回完成: 合并后 {len(result)} 条档案")

        return result


def broad_recall(
    query: str,
    intent: str,
    plan: Optional[SearchPlan] = None,
    filters: Optional[Dict] = None,
    config: Optional[AppConfig] = None,
) -> List[ArchiveDocument]:
    """广泛召回（函数式接口）。

    Args:
        query: 用户查询
        intent: 意图类型
        plan: 检索计划，可选
        filters: 过滤条件，可选
        config: 应用配置，可选

    Returns:
        召回的档案列表
    """
    service = BroadRecallService(config)
    return service.recall(query, intent, plan, filters)
