"""重排+分组+目标判定模块：核心阶段。

职责：
1. 重排：给召回档案打分排序（使用 RerankAgent）
2. 分组：LLM 按主题分类，发现维度（分批：第1批100条发现维度，后续每批50条归类）
3. 目标判定：LLM 标注每个维度是否为用户目标维度（is_target）

输出：
- 目标维度列表（每个维度包含种子档案）
- 明确问题 → 1个目标维度
- 笼统问题 → N个目标维度

设计要点：
- 分批聚类：第1批100条确保多样性覆盖，后续每批50条归类
- 目标判定：明确问题只保留1个目标维度，其余丢弃（解决召回模糊问题）
- LLM prompt 需要充分规则和示例
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Tuple

from ...config import AppConfig, get_config
from ...llm import AgentScopeChatClient
from ...models import ArchiveDocument, Dimension
from ...agents.rerank import RerankAgent

logger = logging.getLogger("documentrag.services.search.rerank_group")


# LLM Prompt:第1批聚类(发现维度)
CLUSTER_FIRST_BATCH_PROMPT = """你是档案主题分类专家.用户查询:"{query}"

档案库初始检索到 {total_count} 条相关档案,现在先分析前 {batch_count} 条.

档案列表(题名+摘要):
{docs_summary}

任务:将这些档案按**主题类别**分组.每个主题类别代表一个信息维度.

重要规则:
1. 判断用户query是否**明确**:
   - **明确**:指向具体信息点(住址,年龄,电话,职务,是谁,多少钱,什么时候)
   - **笼统**:泛泛要信息(信息,情况,资料,了解,调查,介绍)
2. 如果query**明确**,只分出1个目标维度,其他归入"其他信息"
3. 如果query**笼统**,分出2-5个维度,全面覆盖
4. **如果query包含多个人物**(用"和"/"与"/"及"连接,如"张三和李四"),**每个人物单独作为一个维度**
5. 每个档案只能属于1个维度(互斥分类)
6. 维度名称要简洁(2-6个字)
7. 如果某条档案与query无关,归入"不相关"类别

输出JSON(只输出JSON,不要解释):
{{
  "query_type": "明确" 或 "笼统",
  "reasoning": "判断理由(引用query中的关键词)",
  "dimensions": [
    {{
      "dimension_id": "dim_1",
      "dimension_name": "维度名称",
      "description": "该维度包含哪些方面的信息",
      "is_target": true/false,
      "doc_ids": ["RSRM-2027-Y-0001-001", "RSRM-2027-Y-0001-005"]
    }}
  ]
}}

注意:
- query_type="明确"时,只有1个维度 is_target=true,其余 is_target=false
- query_type="笼统"时,所有维度 is_target=true(除了"不相关")
- 多人物查询时,每个人物单独一个维度,都是 is_target=true
- "不相关"类别 is_target 必须为 false
- doc_ids 必须是档案的真实ID(如 RSRM-2027-Y-0001-001),不要用 doc1/doc2 这种假编号
"""


# LLM Prompt：后续批次归类
ASSIGN_TO_DIMENSIONS_PROMPT = """你是档案主题分类专家。用户查询："{query}"

前面已经对档案进行了聚类，发现了以下维度：
{existing_dims_desc}

现在需要处理剩余 {batch_count} 条档案。

档案列表（题名+摘要）：
{docs_summary}

任务：将每条档案归入已有维度，或者创建新维度（如果确实不属于任何已有维度）。

要求：
1. 优先归入已有维度
2. 只有确实不属于任何已有维度时，才创建新维度
3. 新维度的 is_target 遵循已有规则（明确问题只允许1个 is_target=true）

输出JSON（只输出JSON，不要解释）：
{{
  "assignments": [
    {{
      "doc_id": "doc51",
      "dimension_id": "dim_1"
    }},
    {{
      "doc_id": "doc53",
      "dimension_id": "dim_4",
      "is_new_dimension": true,
      "dimension_name": "新维度名称",
      "description": "新维度描述",
      "is_target": false
    }}
  ]
}}
"""


class RerankGroupService:
    """重排+分组+目标判定服务。"""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        reranker: Optional[RerankAgent] = None,
        llm_client: Optional[AgentScopeChatClient] = None,
    ):
        """初始化。

        Args:
            config: 应用配置
            reranker: 重排Agent
            llm_client: LLM客户端
        """
        self.config = config or get_config()
        self.reranker = reranker or RerankAgent(method="feature_fusion")
        self._llm_client = llm_client

    @property
    def llm_client(self) -> AgentScopeChatClient:
        """懒加载LLM客户端。"""
        if self._llm_client is None:
            self._llm_client = AgentScopeChatClient(self.config.llm)
        return self._llm_client

    def rerank_and_group(
        self,
        query: str,
        docs: List[ArchiveDocument],
    ) -> List[Dimension]:
        """重排+分组+目标判定：完整流程。

        Args:
            query: 用户查询
            docs: 召回的档案列表

        Returns:
            目标维度列表（is_target=true 的维度）

        流程：
        1. 重排：给档案打分排序
        2. 分组：LLM 主题聚类（分批）
        3. 目标判定：过滤掉非目标维度
        """
        if not docs:
            logger.warning("召回档案为空，无法分组")
            return []

        # Step 1: 重排
        logger.info(f"开始重排：{len(docs)} 条档案")
        reranked_docs = self.reranker.rerank(query, docs)
        logger.info(f"重排完成：{len(reranked_docs)} 条档案已排序")

        # Step 2: 分组（分批聚类）
        logger.info("开始分组（分批聚类）")
        all_dimensions = self._group_by_topic_batched(query, reranked_docs)
        logger.info(f"分组完成：发现 {len(all_dimensions)} 个维度")

        # Step 3: 目标判定（过滤非目标维度）
        target_dimensions = [d for d in all_dimensions if d.is_target]
        logger.info(f"目标判定完成：{len(target_dimensions)} 个目标维度")

        # 兜底:聚类后无任何目标维度(LLM doc_ids 对不上/全判非目标),不能颗粒无收
        # 退化为单维度——把召回档案直接作为目标,保证至少有结果返回
        if not target_dimensions and docs:
            logger.error(
                "聚类后无目标维度,降级为单维度兜底(召回 %d 条直接作为目标维度)", len(docs),
            )
            target_dimensions = self._finalize_dimensions(
                self._fallback_single_dimension(reranked_docs), reranked_docs,
            )

        for dim in target_dimensions:
            logger.info(f"  - {dim.dimension_name}: {len(dim.seed_docs)} 条种子档案")

        return target_dimensions

    def _group_by_topic_batched(
        self,
        query: str,
        docs: List[ArchiveDocument],
    ) -> List[Dimension]:
        """分批聚类：第1批100条发现维度，后续每批50条归类。

        Args:
            query: 用户查询
            docs: 重排后的档案列表

        Returns:
            所有维度列表（包含 is_target=false 的）
        """
        # 第1批：100条发现维度
        batch_1_size = min(100, len(docs))
        batch_1 = docs[:batch_1_size]

        logger.info(f"第1批聚类：{len(batch_1)} 条档案（发现维度）")
        dimensions = self._cluster_first_batch(query, batch_1)

        if len(docs) <= batch_1_size:
            # 总共不到100条，直接返回
            return self._finalize_dimensions(dimensions, docs)

        # 第2批及后续：每批50条归类
        batch_size = 50
        for i in range(batch_1_size, len(docs), batch_size):
            batch = docs[i:i+batch_size]
            logger.info(f"第{i//batch_size + 1}批归类：{len(batch)} 条档案")
            dimensions = self._assign_to_dimensions(query, batch, dimensions)

        return self._finalize_dimensions(dimensions, docs)

    def _cluster_first_batch(
        self,
        query: str,
        docs: List[ArchiveDocument],
    ) -> List[Dict]:
        """第1批聚类：发现维度。

        Args:
            query: 用户查询
            docs: 第1批档案（100条）

        Returns:
            维度列表（dict格式，包含 dimension_id/name/description/is_target/doc_ids）
        """
        # 构造 docs_summary
        docs_summary = self._format_docs_summary(docs)

        # 构造 prompt
        prompt = CLUSTER_FIRST_BATCH_PROMPT.format(
            query=query,
            total_count=len(docs),
            batch_count=len(docs),
            docs_summary=docs_summary,
        )

        # 调用 LLM
        try:
            response = self.llm_client.generate(prompt, max_tokens=2000, temperature=0.1)
            result = self._parse_json(response)

            if not result or "dimensions" not in result:
                logger.error(f"LLM 返回格式错误: {response[:200]}")
                return self._fallback_single_dimension(docs)

            query_type = result.get("query_type", "笼统")
            reasoning = result.get("reasoning", "")
            dimensions = result.get("dimensions", [])

            logger.info(f"LLM 判断: query_type={query_type}, reasoning={reasoning}")
            logger.info(f"发现 {len(dimensions)} 个维度")

            return dimensions

        except Exception as e:
            logger.error(f"LLM 聚类失败: {e}")
            return self._fallback_single_dimension(docs)

    def _assign_to_dimensions(
        self,
        query: str,
        docs: List[ArchiveDocument],
        existing_dimensions: List[Dict],
    ) -> List[Dict]:
        """后续批次归类：将档案归入已有维度或新建维度。

        Args:
            query: 用户查询
            docs: 当前批次档案
            existing_dimensions: 已有维度列表

        Returns:
            更新后的维度列表
        """
        # 构造已有维度描述
        existing_dims_desc = "\n".join([
            f"- {d['dimension_id']}: {d['dimension_name']} - {d['description']} (is_target={d.get('is_target', False)})"
            for d in existing_dimensions
        ])

        # 构造 docs_summary
        docs_summary = self._format_docs_summary(docs)

        # 构造 prompt
        prompt = ASSIGN_TO_DIMENSIONS_PROMPT.format(
            query=query,
            existing_dims_desc=existing_dims_desc,
            batch_count=len(docs),
            docs_summary=docs_summary,
        )

        # 调用 LLM
        try:
            response = self.llm_client.generate(prompt, max_tokens=2000, temperature=0.1)
            result = self._parse_json(response)

            if not result or "assignments" not in result:
                logger.error(f"LLM 返回格式错误: {response[:200]}")
                # 降级：全部归入第一个维度
                return self._fallback_assign_all(docs, existing_dimensions)

            assignments = result.get("assignments", [])

            # 处理分配结果
            for assignment in assignments:
                doc_id = assignment.get("doc_id")
                dim_id = assignment.get("dimension_id")

                if assignment.get("is_new_dimension"):
                    # 创建新维度
                    existing_dimensions.append({
                        "dimension_id": dim_id,
                        "dimension_name": assignment.get("dimension_name", ""),
                        "description": assignment.get("description", ""),
                        "is_target": assignment.get("is_target", False),
                        "doc_ids": [doc_id],
                    })
                else:
                    # 归入已有维度
                    for dim in existing_dimensions:
                        if dim["dimension_id"] == dim_id:
                            if "doc_ids" not in dim:
                                dim["doc_ids"] = []
                            dim["doc_ids"].append(doc_id)
                            break

            return existing_dimensions

        except Exception as e:
            logger.error(f"LLM 归类失败: {e}")
            return self._fallback_assign_all(docs, existing_dimensions)

    def _finalize_dimensions(
        self,
        dimensions_data: List[Dict],
        all_docs: List[ArchiveDocument],
    ) -> List[Dimension]:
        """将维度数据转换为 Dimension 对象，包含种子档案。

        Args:
            dimensions_data: 维度数据（dict列表）
            all_docs: 所有档案

        Returns:
            Dimension 对象列表
        """
        doc_dict = {d.doc_id: d for d in all_docs}

        final_dimensions = []
        for dim_data in dimensions_data:
            # 跳过"不相关"类别
            if dim_data.get("dimension_name") in ["不相关", "其他信息"]:
                if not dim_data.get("is_target", False):
                    continue

            # 获取种子档案
            doc_ids = dim_data.get("doc_ids", [])
            seed_docs = [doc_dict[doc_id] for doc_id in doc_ids if doc_id in doc_dict]

            if not seed_docs:
                logger.warning(
                    "维度 %s 没有种子档案，跳过 (LLM返回doc_ids=%s 均不在召回集内)",
                    dim_data.get("dimension_name"), doc_ids,
                )
                continue

            dimension = Dimension(
                dimension_id=dim_data.get("dimension_id", ""),
                dimension_name=dim_data.get("dimension_name", ""),
                description=dim_data.get("description", ""),
                is_target=dim_data.get("is_target", False),
                seed_docs=seed_docs,
            )

            final_dimensions.append(dimension)

        return final_dimensions

    def _format_docs_summary(self, docs: List[ArchiveDocument]) -> str:
        """格式化档案摘要为 LLM 可读格式。

        Args:
            docs: 档案列表

        Returns:
            格式化后的字符串
        """
        lines = []
        for i, doc in enumerate(docs, 1):
            lines.append(f"{i}. [{doc.doc_id}] {doc.title}")
            # 正文只取前200字
            snippet = doc.content[:200] if doc.content else ""
            if snippet:
                lines.append(f"   摘要: {snippet}")
            lines.append("")  # 空行
        return "\n".join(lines)

    def _parse_json(self, text: str) -> Optional[Dict]:
        """从 LLM 输出中提取 JSON。

        Args:
            text: LLM 输出文本

        Returns:
            解析后的 dict，失败返回 None
        """
        if not text:
            return None

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # 尝试提取 JSON 片段
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass

        return None

    def _fallback_single_dimension(
        self,
        docs: List[ArchiveDocument],
    ) -> List[Dict]:
        """降级策略：LLM 失败时，所有档案归为一个维度。

        Args:
            docs: 档案列表

        Returns:
            单一维度的列表
        """
        logger.warning("LLM 聚类失败，降级为单一维度")
        return [{
            "dimension_id": "dim_1",
            "dimension_name": "相关信息",
            "description": "所有相关档案",
            "is_target": True,
            "doc_ids": [d.doc_id for d in docs],
        }]

    def _fallback_assign_all(
        self,
        docs: List[ArchiveDocument],
        existing_dimensions: List[Dict],
    ) -> List[Dict]:
        """降级策略：LLM 归类失败时，全部归入第一个维度。

        Args:
            docs: 档案列表
            existing_dimensions: 已有维度列表

        Returns:
            更新后的维度列表
        """
        if not existing_dimensions:
            return self._fallback_single_dimension(docs)

        logger.warning("LLM 归类失败，全部归入第一个维度")
        first_dim = existing_dimensions[0]
        if "doc_ids" not in first_dim:
            first_dim["doc_ids"] = []
        first_dim["doc_ids"].extend([d.doc_id for d in docs])

        return existing_dimensions


def rerank_and_group(
    query: str,
    docs: List[ArchiveDocument],
    config: Optional[AppConfig] = None,
) -> List[Dimension]:
    """重排+分组+目标判定（函数式接口）。

    Args:
        query: 用户查询
        docs: 召回的档案列表
        config: 应用配置，可选

    Returns:
        目标维度列表
    """
    service = RerankGroupService(config)
    return service.rerank_and_group(query, docs)
