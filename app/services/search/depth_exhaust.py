"""深度穷尽模块：在单个维度内纵向挖掘所有相关档案。

职责：
1. 从种子档案开始，抽取线索
2. 用线索检索，获取新档案
3. LLM 过滤：只保留属于本维度的档案
4. 循环直到查不到新档案（自然收敛）

停止条件：
- 抽不到线索
- 检索无新档案
- LLM 过滤后无新档案
- 达到最大轮次（max_rounds=10，兜底保护）

设计要点：
- 维度边界控制：每轮用 LLM 过滤，给参考档案帮助判断
- 去重：seen_ids 追踪已处理档案
- 线索提取：从档案中提取人名、机构、文号、时间等
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Set

from ...config import AppConfig, get_config
from ...llm import AgentScopeChatClient
from ...models import ArchiveDocument, Dimension
from ...agents.hybrid_retrieval import HybridRetrievalAgent

logger = logging.getLogger("documentrag.services.search.depth_exhaust")


# LLM Prompt：维度边界过滤
DIMENSION_FILTER_PROMPT = """你是档案分类专家。当前维度：**{dimension_name}**
维度定义：{dimension_desc}

参考档案（该维度的典型档案）：
{reference_docs}

待判断档案（{count} 条）：
{candidate_docs}

任务：判断每条待判断档案是否属于"{dimension_name}"维度。

要求：
1. 只有内容确实属于该维度的才保留
2. 参考档案帮助理解维度边界，但不是唯一标准
3. 如果档案内容跨多个维度，按主要内容判断

输出JSON（只输出JSON，不要解释）：
{{
  "filtered_doc_ids": ["doc1", "doc5", ...]
}}
"""


class DepthExhaustService:
    """深度穷尽服务：单维度内挖掘所有相关档案。"""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        llm_client: Optional[AgentScopeChatClient] = None,
        retrieval_agent: Optional[HybridRetrievalAgent] = None,
    ):
        """初始化。

        Args:
            config: 应用配置
            llm_client: LLM客户端
            retrieval_agent: 混合检索Agent
        """
        self.config = config or get_config()
        self._llm_client = llm_client
        self._retrieval_agent = retrieval_agent

    @property
    def llm_client(self) -> AgentScopeChatClient:
        """懒加载LLM客户端。"""
        if self._llm_client is None:
            self._llm_client = AgentScopeChatClient(self.config.llm)
        return self._llm_client

    @property
    def retrieval_agent(self) -> HybridRetrievalAgent:
        """懒加载检索Agent。"""
        if self._retrieval_agent is None:
            self._retrieval_agent = HybridRetrievalAgent(self.config)
        return self._retrieval_agent

    def exhaust_dimension(
        self,
        dimension: Dimension,
        original_query: str,
        max_rounds: int = 10,
    ) -> List[ArchiveDocument]:
        """在单个维度内深度穷尽。

        Args:
            dimension: 维度对象（包含种子档案）
            original_query: 用户原始查询
            max_rounds: 最大挖掘轮次（兜底保护）

        Returns:
            该维度的所有档案（穷尽）

        流程：
        1. 从种子档案开始
        2. 循环：抽线索 → 检索 → 去重 → LLM过滤 → 累加
        3. 直到无新档案或达到最大轮次
        """
        logger.info(f"维度[{dimension.dimension_name}] 开始深度穷尽")
        logger.info(f"  种子档案: {len(dimension.seed_docs)} 条")

        all_docs = list(dimension.seed_docs)
        seen_ids: Set[str] = {d.doc_id for d in all_docs}
        current_batch = dimension.seed_docs

        round_num = 1

        while round_num <= max_rounds:
            logger.info(f"维度[{dimension.dimension_name}] 第{round_num}轮深度挖掘")

            # Step 1: 从当前批次抽取线索
            clues = self._extract_clues(current_batch)
            if not clues:
                logger.info(f"维度[{dimension.dimension_name}] 无法抽取更多线索，停止")
                break

            logger.info(f"  抽取线索: {len(clues)} 个 - {clues[:5]}...")

            # Step 2: 用线索检索
            new_docs = self._search_with_clues(original_query, clues, top_k=10)
            if not new_docs:
                logger.info(f"维度[{dimension.dimension_name}] 线索检索无结果，停止")
                break

            # Step 3: 去重
            new_docs = [d for d in new_docs if d.doc_id not in seen_ids]
            if not new_docs:
                logger.info(f"维度[{dimension.dimension_name}] 检索无新档案，停止")
                break

            logger.info(f"  检索到新档案: {len(new_docs)} 条")

            # Step 4: LLM 过滤（只保留该维度的档案）
            filtered_docs = self._filter_by_dimension(
                dimension=dimension,
                candidate_docs=new_docs,
                reference_docs=all_docs[:5],  # 给前5条作为参考
            )

            if not filtered_docs:
                logger.info(f"维度[{dimension.dimension_name}] 新档案均不属于该维度，停止")
                break

            logger.info(f"  LLM过滤后: {len(filtered_docs)} 条属于该维度")

            # Step 5: 累加
            all_docs.extend(filtered_docs)
            seen_ids.update(d.doc_id for d in filtered_docs)
            current_batch = filtered_docs

            round_num += 1

        if round_num > max_rounds:
            logger.warning(f"维度[{dimension.dimension_name}] 达到最大轮次{max_rounds}，强制停止")

        logger.info(f"维度[{dimension.dimension_name}] 深度穷尽完成，共{len(all_docs)}条档案")

        return all_docs

    def _extract_clues(self, docs: List[ArchiveDocument]) -> List[str]:
        """从档案中提取线索(只用 metadata.rm 人名字段,避免正则噪音).

        Args:
            docs: 档案列表

        Returns:
            线索列表(去重)

        策略:
        - **只从 metadata.rm 提取人名**(结构化字段,准确率高)
        - **不用正则从正文猜人名**(中文人名无法准确正则,噪音极大)
        - **不提取机构名(zrz)/文号(wh)**(避免"查人"漂移成"查机构")
        - 最多取 10 个线索(避免检索次数过多)
        """
        clues: Set[str] = set()

        for doc in docs:
            # 只从 metadata.rm 提取人名(不用正则瞎猜)
            if doc.metadata:
                rm = doc.metadata.get("rm", "")
                if rm:
                    # rm 可能是多人名("A,B,C"),拆分
                    names = re.split(r'[、,，]', str(rm))
                    for n in names:
                        n = n.strip()
                        # 只保留2-4字的纯中文
                        if n and 2 <= len(n) <= 4 and re.match(r'^[一-龥]+$', n):
                            # 去掉常见后缀
                            n = re.sub(r'(同志|先生|女士|教授|主任|经理|总监|厅长|局长|主席)$', '', n)
                            if len(n) >= 2:
                                clues.add(n)

        # 过滤:去除常见非人名词
        stop_words = {'年月', '月日', '日期', '附件', '通知', '决定', '会议', '工作', '管理', '服务', '任免', '职务'}
        clues = {c for c in clues if c not in stop_words}

        # 转为列表,最多取10个
        clue_list = list(clues)[:10]

        logger.info("提取线索(仅rm字段): %d个 - %s", len(clue_list), clue_list)

        return clue_list

    def _search_with_clues(
        self,
        original_query: str,
        clues: List[str],
        top_k: int = 10,
    ) -> List[ArchiveDocument]:
        """用线索检索档案。

        Args:
            original_query: 用户原始查询
            clues: 线索列表
            top_k: 每个线索检索top_k条

        Returns:
            检索到的档案列表（去重）

        策略：
        - 每个线索构造查询："原query + 线索"
        - 用混合检索（复用现有能力）
        - 合并去重
        """
        all_docs: Dict[str, ArchiveDocument] = {}

        for clue in clues:
            # 构造查询
            clue_query = f"{original_query} {clue}"

            # 检索（使用简单的混合检索）
            try:
                # 直接用 breadth searcher
                from .breadth import BreadthSearcher
                from ...models import SearchPlan

                searcher = BreadthSearcher(self.config)
                plan = SearchPlan(
                    intent="simple",
                    keywords=[clue],
                    rewrites=[],
                    filters={},
                )

                docs = searcher.search(plan=plan, query=clue_query, top_k=top_k)

                # 合并去重
                for doc in docs:
                    if doc.doc_id not in all_docs:
                        all_docs[doc.doc_id] = doc

            except Exception as e:
                logger.warning(f"线索'{clue}'检索失败: {e}")
                continue

        return list(all_docs.values())

    def _filter_by_dimension(
        self,
        dimension: Dimension,
        candidate_docs: List[ArchiveDocument],
        reference_docs: List[ArchiveDocument],
    ) -> List[ArchiveDocument]:
        """LLM 判断档案是否属于该维度。

        Args:
            dimension: 维度对象
            candidate_docs: 待判断档案
            reference_docs: 参考档案（该维度的典型档案）

        Returns:
            属于该维度的档案列表
        """
        if not candidate_docs:
            return []

        # 构造参考档案描述
        reference_desc = self._format_docs_for_filter(reference_docs[:5])

        # 构造待判断档案描述
        candidate_desc = self._format_docs_for_filter(candidate_docs)

        # 构造 prompt
        prompt = DIMENSION_FILTER_PROMPT.format(
            dimension_name=dimension.dimension_name,
            dimension_desc=dimension.description,
            reference_docs=reference_desc,
            count=len(candidate_docs),
            candidate_docs=candidate_desc,
        )

        # 调用 LLM
        try:
            response = self.llm_client.generate(prompt, max_tokens=500, temperature=0.1)
            result = self._parse_json(response)

            if not result or "filtered_doc_ids" not in result:
                logger.warning(f"LLM 过滤返回格式错误，降级保留所有档案")
                return candidate_docs

            filtered_ids = set(result["filtered_doc_ids"])
            filtered_docs = [d for d in candidate_docs if d.doc_id in filtered_ids]

            logger.info(f"  LLM 过滤: {len(candidate_docs)} → {len(filtered_docs)}")

            return filtered_docs

        except Exception as e:
            logger.error(f"LLM 维度过滤失败: {e}，降级保留所有档案")
            return candidate_docs

    def _format_docs_for_filter(self, docs: List[ArchiveDocument]) -> str:
        """格式化档案为 LLM 可读格式（用于维度过滤）。

        Args:
            docs: 档案列表

        Returns:
            格式化后的字符串
        """
        lines = []
        for i, doc in enumerate(docs, 1):
            lines.append(f"{i}. [{doc.doc_id}] {doc.title}")
            # 正文只取前100字
            snippet = doc.content[:100] if doc.content else ""
            if snippet:
                lines.append(f"   内容: {snippet}...")
            lines.append("")
        return "\n".join(lines)

    def _parse_json(self, text: str) -> Optional[Dict]:
        """从 LLM 输出中提取 JSON。"""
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


def depth_exhaust(
    dimension: Dimension,
    original_query: str,
    max_rounds: int = 10,
    config: Optional[AppConfig] = None,
) -> List[ArchiveDocument]:
    """深度穷尽（函数式接口）。

    Args:
        dimension: 维度对象
        original_query: 用户原始查询
        max_rounds: 最大挖掘轮次
        config: 应用配置，可选

    Returns:
        该维度的所有档案
    """
    service = DepthExhaustService(config)
    return service.exhaust_dimension(dimension, original_query, max_rounds)
