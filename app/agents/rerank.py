"""Rerank Agent - 重排序Agent。

功能：
对检索结果进行重新排序，提高相关性准确率。

策略：
1. LLM-based重排序：用LLM判断query-document相关性（准确但慢）
2. Cross-Encoder重排序：用专门的Rerank模型（快且准，但需要模型部署）
3. 特征融合重排序：结合多个特征计算最终得分（快速fallback）

输入：查询 + 文档列表
输出：重排序后的文档列表
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import List, Optional

from .base import BaseAgentScopeAgent
from ..models import ArchiveDocument

logger = logging.getLogger("documentrag.agents.rerank")

RERANK_PROMPT = """你是档案相关性评分专家。判断档案与用户查询的相关性,只输出一个0.0-1.0之间的数字,不要解释。
高度相关0.9-1.0,中等相关0.6-0.8,低相关0.3-0.5,不相关0.0-0.2。"""


class RerankAgent(BaseAgentScopeAgent):
    """重排序Agent - 提高检索结果的相关性排序。

    - feature_fusion(默认): 纯特征打分,不调用大模型
    - llm_based: 基于 AgentScope Agent 逐条判断相关性
    """

    agent_name = "Reranker"
    system_prompt = RERANK_PROMPT
    max_iters = 1

    def __init__(self, llm_client=None, method: str = "feature_fusion"):
        """初始化。

        Args:
            llm_client: 兼容旧接口,实际不用(AgentScope自己管理model)
            method: 重排序方法（llm_based | feature_fusion）
        """
        super().__init__()
        self._legacy_llm_client = llm_client  # 保留兼容性,不实际使用
        self.method = method

    def rerank(
        self,
        query: str,
        documents: List[ArchiveDocument],
        top_k: Optional[int] = None
    ) -> List[ArchiveDocument]:
        """重排序文档列表。

        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回top-k个文档（None表示返回全部）

        Returns:
            重排序后的文档列表
        """
        if not documents:
            return []

        if len(documents) == 1:
            return documents

        # 根据方法选择重排序策略
        if self.method == "llm_based":
            reranked = self._llm_based_rerank(query, documents)
        elif self.method == "feature_fusion":
            reranked = self._feature_fusion_rerank(query, documents)
        else:
            logger.warning(f"未知的重排序方法: {self.method}，使用feature_fusion")
            reranked = self._feature_fusion_rerank(query, documents)

        # 截取top-k
        if top_k is not None and top_k > 0:
            reranked = reranked[:top_k]

        logger.info(f"✅ 重排序完成，输入{len(documents)}条，输出{len(reranked)}条")

        return reranked

    def _feature_fusion_rerank(
        self,
        query: str,
        documents: List[ArchiveDocument]
    ) -> List[ArchiveDocument]:
        """特征融合重排序：结合多个特征计算最终得分（快速方法）。

        特征：
        1. 原始得分（来自检索）
        2. 标题匹配度
        3. 内容长度质量
        4. 时间新鲜度（如果query包含时间信息）
        """
        import re
        from datetime import datetime

        # 提取query中的关键词
        query_keywords = self._extract_keywords_simple(query)

        # 提取query中的年份
        query_years = re.findall(r'(\d{4})', query)
        target_year = int(query_years[0]) if query_years else None

        reranked_docs = []
        for doc in documents:
            # 特征1: 原始得分（权重40%）
            original_score = doc.score

            # 特征2: 标题匹配度（权重30%）
            title_match_score = self._calculate_match_score(query_keywords, doc.title)

            # 特征3: 内容质量（权重20%）
            content_quality = self._calculate_content_quality(doc.content)

            # 特征4: 时间相关性（权重10%）
            time_relevance = self._calculate_time_relevance(doc.date, target_year)

            # 综合得分
            final_score = (
                original_score * 0.4 +
                title_match_score * 0.3 +
                content_quality * 0.2 +
                time_relevance * 0.1
            )

            # 创建新的文档对象（更新score）
            reranked_doc = ArchiveDocument(
                doc_id=doc.doc_id,
                title=doc.title,
                content=doc.content,
                date=doc.date,
                metadata=doc.metadata,
                score=final_score
            )
            reranked_docs.append(reranked_doc)

        # 按最终得分排序
        reranked_docs.sort(key=lambda d: d.score, reverse=True)

        return reranked_docs

    def _llm_based_rerank(
        self,
        query: str,
        documents: List[ArchiveDocument]
    ) -> List[ArchiveDocument]:
        """LLM-based重排序：基于 AgentScope Agent 判断相关性（准确但慢，适合top候选）。

        注意：这个方法成本高，建议只对top-20候选使用。
        """
        if len(documents) > 20:
            logger.warning(f"⚠️ LLM重排序输入过多（{len(documents)}条），截取top-20")
            documents = documents[:20]

        return asyncio.run(self._llm_based_rerank_async(query, documents))

    async def _llm_based_rerank_async(
        self,
        query: str,
        documents: List[ArchiveDocument]
    ) -> List[ArchiveDocument]:
        """逐条调用 Agent 打分。每条打分前清空对话上下文,保证无状态独立评分。"""
        scored_docs = []

        for i, doc in enumerate(documents, 1):
            try:
                user_content = (
                    f"用户查询：{query}\n\n"
                    f"档案信息：\n标题：{doc.title}\n时间：{doc.date}\n"
                    f"内容摘要：{doc.content[:200]}...\n\n"
                    f"相关性评分："
                )

                # 清空上下文:逐条独立评分,避免上一条结果污染下一条
                self.agentscope_agent.state.context.clear()
                response = await self._chat_text_async(user_content)

                # 解析得分
                score_match = re.search(r'0\.\d+|1\.0|0|1', response or "")
                if score_match:
                    llm_score = float(score_match.group(0))
                else:
                    llm_score = doc.score  # 解析失败，使用原始得分

                # 融合原始得分和LLM得分
                final_score = llm_score * 0.7 + doc.score * 0.3

                reranked_doc = ArchiveDocument(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    content=doc.content,
                    date=doc.date,
                    metadata=doc.metadata,
                    score=final_score
                )
                scored_docs.append(reranked_doc)

            except Exception as e:
                logger.warning(f"⚠️ LLM重排序第{i}条失败: {e}，保留原始得分")
                scored_docs.append(doc)

        # 按最终得分排序
        scored_docs.sort(key=lambda d: d.score, reverse=True)

        return scored_docs

    def _extract_keywords_simple(self, text: str) -> List[str]:
        """简单提取关键词。"""
        import re
        stopwords = {"的", "了", "是", "在", "和", "与", "或", "等", "有"}
        words = re.findall(r'[一-龥]+', text)
        keywords = [w for w in words if len(w) >= 2 and w not in stopwords]
        return keywords[:10]

    def _calculate_match_score(self, keywords: List[str], text: str) -> float:
        """计算关键词匹配得分。"""
        if not keywords:
            return 0.5

        matches = sum(1 for kw in keywords if kw in text)
        return min(matches / len(keywords), 1.0)

    def _calculate_content_quality(self, content: str) -> float:
        """计算内容质量得分（基于长度和结构）。"""
        if not content:
            return 0.0

        length = len(content)

        # 理想长度：100-2000字
        if 100 <= length <= 2000:
            return 1.0
        elif length < 100:
            return length / 100.0
        else:
            return 0.8  # 过长也不是坏事，但可能不够聚焦

    def _calculate_time_relevance(self, doc_date: str, target_year: Optional[int]) -> float:
        """计算时间相关性得分。"""
        if not target_year or not doc_date:
            return 0.5  # 无法判断，给中性分

        import re
        doc_years = re.findall(r'(\d{4})', doc_date)
        if not doc_years:
            return 0.5

        doc_year = int(doc_years[0])

        # 计算年份差距
        year_diff = abs(doc_year - target_year)

        if year_diff == 0:
            return 1.0
        elif year_diff <= 1:
            return 0.9
        elif year_diff <= 3:
            return 0.7
        elif year_diff <= 5:
            return 0.5
        else:
            return 0.3
