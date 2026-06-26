"""信息漂移编排器:遍历维度 深挖 总结 流式返回.

职责:
1. 遍历目标维度列表
2. 对每个维度调用深度穷尽
3. 跨维度去重(memory_pool)
4. LLM 总结该维度信息 + 生成溯源
5. 流式返回 DriftBatch

输出:
- Generator[DriftBatch],每个维度返回一个 batch
- 单维度问题 → 1 个 batch
- 多维度问题 → N 个 batch

设计要点:
- 跨维度去重:memory_pool 记录所有已返回的 doc_id
- 总结+溯源:LLM 整合档案内容,生成连贯总结并标注来源
- 流式返回:yield DriftBatch,前端可逐批展示
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, Generator, List, Optional, Set

from ...config import AppConfig, get_config
from ...llm import AgentScopeChatClient
from ...models import ArchiveDocument, Citation, Dimension, DriftBatch
from .depth_exhaust import DepthExhaustService

logger = logging.getLogger("documentrag.services.search.drift_orchestrator")


# LLM Prompt:问答式总结+溯源(只说查询主体相关信息)
SUMMARIZE_WITH_QA_PROMPT = """你是档案问答专家.用户查询:"{query}"

当前维度:**{dimension_name}**
维度定义:{dimension_desc}

该维度下检索到 {doc_count} 条档案:

{docs_content}

任务:
1. 提炼一个核心问题(10-20字疑问句,针对该维度)
2. 用200-300字回答该问题,要求:
   - **只回答与查询主体({query_subject})直接相关的信息**
   - **不要提及其他无关人物/机构/事件**
   - 按时间顺序或逻辑顺序组织
3. 对答案中的每个关键信息点,标注来源档案ID和原文证据

输出JSON(只输出JSON,不要解释):
{{
  "question": "该维度的核心问题(疑问句)",
  "answer": "精炼的回答,只说{query_subject}相关信息",
  "sources": [
    {{
      "claim": "答案中的某个信息点(简短陈述)",
      "doc_id": "档案ID",
      "doc_title": "档案题名",
      "evidence": "档案中支持该信息的原文片段(20-100字,原文引用)"
    }}
  ]
}}

要求:
- question 要针对该维度,自然流畅
- answer 只包含与{query_subject}直接相关的信息,不要混入其他人物/机构
- sources 至少3-5条,覆盖answer中的关键信息点
- evidence 必须是档案原文,不要改写
"""


class DriftOrchestratorService:
    """信息漂移编排服务 - 遍历维度 深挖 总结 漂移."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        depth_service: Optional[DepthExhaustService] = None,
        llm_client: Optional[AgentScopeChatClient] = None,
    ):
        """初始化.

        Args:
            config: 应用配置
            depth_service: 深度穷尽服务
            llm_client: LLM客户端
        """
        self.config = config or get_config()
        self.depth_service = depth_service or DepthExhaustService(config)
        self._llm_client = llm_client

    @property
    def llm_client(self) -> AgentScopeChatClient:
        """懒加载LLM客户端."""
        if self._llm_client is None:
            self._llm_client = AgentScopeChatClient(self.config.llm)
        return self._llm_client

    def drift(
        self,
        dimensions: List[Dimension],
        original_query: str,
    ) -> Generator[DriftBatch, None, None]:
        """信息漂移:遍历维度 深挖 总结 流式返回.

        Args:
            dimensions: 目标维度列表(is_target=true)
            original_query: 用户原始查询

        Yields:
            DriftBatch(每个维度一个batch)

        流程:
        1. 遍历每个目标维度
        2. 深度穷尽该维度
        3. 跨维度去重
        4. LLM 总结+溯源
        5. yield DriftBatch
        """
        if not dimensions:
            logger.warning("目标维度列表为空,无法漂移")
            return

        memory_pool: Set[str] = set()  # 跨维度去重池

        for i, dimension in enumerate(dimensions, 1):
            logger.info(f"开始处理维度{i}/{len(dimensions)}: {dimension.dimension_name}")

            # Step 1: 深度穷尽该维度
            all_docs = self.depth_service.exhaust_dimension(
                dimension=dimension,
                original_query=original_query,
            )
            logger.info(
                "维度[%s] 深度穷尽: 种子%d → 穷尽后%d 条",
                dimension.dimension_name, len(dimension.seed_docs), len(all_docs),
            )

            # Step 2: 跨维度去重
            new_docs = [d for d in all_docs if d.doc_id not in memory_pool]
            memory_pool.update(d.doc_id for d in new_docs)

            if not new_docs:
                logger.info(f"维度[{dimension.dimension_name}] 去重后无新档案,跳过")
                continue

            logger.info("维度[%s] 去重后: %d 条档案", dimension.dimension_name, len(new_docs))

            # Step 3: LLM 总结+溯源(问答式)
            question, answer, sources = self._summarize_with_citations(
                dimension=dimension,
                docs=new_docs,
                query=original_query,
            )

            # Step 4: 构造 DriftBatch
            batch = DriftBatch(
                batch_id=i,
                dimension_name=dimension.dimension_name,
                documents=new_docs,
                document_count=len(new_docs),
                question=question,
                answer=answer,
                sources=sources,
                is_final=(i == len(dimensions)),
                metadata={
                    "dimension_id": dimension.dimension_id,
                    "dimension_description": dimension.description,
                    "total_docs_before_dedup": len(all_docs),
                },
                # 向后兼容旧字段
                summary=f"{question}\n{answer}",
                citations=sources,
            )

            logger.info(f"维度[{dimension.dimension_name}] 漂移完成: {len(new_docs)} 条档案")

            # Step 5: 流式返回
            yield batch

    def _summarize_with_citations(
        self,
        dimension: Dimension,
        docs: List[ArchiveDocument],
        query: str,
    ) -> tuple[str, str, List[Citation]]:
        """LLM 总结该维度信息,生成问答+溯源.

        Args:
            dimension: 维度对象
            docs: 该维度的档案列表
            query: 用户原始查询

        Returns:
            (question, answer, sources)

        策略:
        - 档案数 <= 20:一次性总结
        - 档案数 > 20:分批总结(每批20条),再合并
        """
        if len(docs) <= 20:
            return self._summarize_single_batch(dimension, docs, query)
        else:
            return self._summarize_large_batch(dimension, docs, query)

    def _extract_query_subject(self, query: str) -> str:
        """从查询中提取主体(人名/机构名/事件).

        Args:
            query: 用户查询

        Returns:
            查询主体,如"扈万泰" "四川省"
        """
        # 简单正则提取人名(中文2-4字)或机构名
        import re
        patterns = [
            r'([\\u4e00-\\u9fa5]{2,4})(?:的|相关|信息|任免)',  # 人名模式
            r'([\\u4e00-\\u9fa5]{3,10}(?:省|市|区|县|部|局|厅|委))',  # 机构模式
        ]
        for p in patterns:
            m = re.search(p, query)
            if m:
                return m.group(1)
        # 兜底:返回查询去掉常见口语词
        return re.sub(r'帮我|查|一下|信息|的', '', query).strip() or '相关内容'

    def _summarize_single_batch(
        self,
        dimension: Dimension,
        docs: List[ArchiveDocument],
        query: str,
    ) -> tuple[str, str, List[Citation]]:
        """单批总结(档案数 <= 20).

        Args:
            dimension: 维度对象
            docs: 档案列表
            query: 用户查询

        Returns:
            (question, answer, sources)
        """
        # 提取查询主体
        query_subject = self._extract_query_subject(query)

        # 构造档案内容
        docs_content = self._format_docs_for_summary(docs)

        # 构造 prompt
        prompt = SUMMARIZE_WITH_QA_PROMPT.format(
            query=query,
            query_subject=query_subject,
            dimension_name=dimension.dimension_name,
            dimension_desc=dimension.description,
            doc_count=len(docs),
            docs_content=docs_content,
        )

        # 调用 LLM
        try:
            response = self.llm_client.generate(prompt, max_tokens=2000, temperature=0.3)
            result = self._parse_json(response)

            if not result:
                logger.error("LLM 总结返回格式错误,使用降级总结")
                return self._fallback_summary(dimension, docs, query)

            question = result.get("question", f"{dimension.dimension_name}相关信息是什么?")
            answer = result.get("answer", "")
            sources_data = result.get("sources", [])

            # 构造 Citation 对象
            sources = []
            for src in sources_data:
                sources.append(Citation(
                    claim=src.get("claim", ""),
                    doc_id=src.get("doc_id", ""),
                    doc_title=src.get("doc_title", ""),
                    evidence=src.get("evidence", ""),
                    start_pos=-1,
                ))

            logger.info(
                "LLM 总结完成: question=%s answer=%d字 sources=%d条",
                question, len(answer), len(sources),
            )

            return question, answer, sources

        except Exception as e:
            logger.error("LLM 总结失败: %s,使用降级总结", e)
            return self._fallback_summary(dimension, docs, query)

    def _summarize_large_batch(
        self,
        dimension: Dimension,
        docs: List[ArchiveDocument],
        query: str,
    ) -> tuple[str, str, List[Citation]]:
        """大批量总结(档案数 > 20):分批总结再合并.

        Args:
            dimension: 维度对象
            docs: 档案列表
            query: 用户查询

        Returns:
            (question, answer, sources)

        策略:
        1. 每20条档案生成一个子总结
        2. 收集所有子总结的 sources
        3. 合并所有子总结为最终 question+answer
        """
        batch_size = 20
        sub_questions = []
        sub_answers = []
        all_sources = []

        # 分批总结
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i:i+batch_size]
            logger.info("分批总结: 第%d批,%d条档案", i//batch_size + 1, len(batch_docs))

            question, answer, sources = self._summarize_single_batch(
                dimension, batch_docs, query
            )

            sub_questions.append(question)
            sub_answers.append(answer)
            all_sources.extend(sources)

        # 合并子总结:过滤"未找到"的废话,只保留有实质内容的答案
        final_question = sub_questions[0] if sub_questions else f"{dimension.dimension_name}是什么?"

        # 过滤掉"未找到/未发现/没有/尚未"的废话答案或废话句子
        valid_answers = []
        for a in sub_answers:
            # 按句号分句,过滤掉废话句
            sentences = re.split(r'[。.]', a)
            useful_sentences = [
                s for s in sentences
                if not re.search(r'未找到|未发现|没有查询到|无法确定|均未提及|尚未发现|均未检索到', s, re.IGNORECASE)
                and len(s.strip()) > 10  # 过滤过短的句子
            ]
            if useful_sentences:
                valid_answers.append('。'.join(useful_sentences) + '。')

        # 如果全是"未找到",保留第一个
        if not valid_answers:
            valid_answers = [sub_answers[0]] if sub_answers else ["未找到相关信息"]

        # 如果只有1个有效答案,直接返回
        if len(valid_answers) == 1:
            final_answer = valid_answers[0]
        else:
            # 多个有效答案:用 LLM 智能合并(去重去矛盾)
            final_answer = self._merge_answers_with_llm(
                dimension, valid_answers, query
            )

        logger.info("合并%d个子总结: 过滤后%d个有效 最终%d字",
                    len(sub_answers), len(valid_answers), len(final_answer))

        return final_question, final_answer, all_sources

    def _merge_answers_with_llm(
        self,
        dimension: Dimension,
        answers: List[str],
        query: str,
    ) -> str:
        """用 LLM 智能合并多个子答案(去重去矛盾,归纳为连贯回答).

        Args:
            dimension: 维度对象
            answers: 多个子答案列表
            query: 用户查询

        Returns:
            合并后的最终答案
        """
        query_subject = self._extract_query_subject(query)

        # 构造合并 prompt
        answers_text = "\n\n".join([
            f"片段{i+1}: {a}"
            for i, a in enumerate(answers)
        ])

        prompt = f"""你是信息归纳专家.用户查询:"{query}"

以下是关于"{dimension.dimension_name}"的多个答案片段:

{answers_text}

任务:将这些答案片段合并为一段连贯 精炼的最终回答(200-300字),要求:
1. 去除重复信息
2. 解决矛盾(如果片段间有冲突,保留最可信的)
3. 只保留与{query_subject}直接相关的实质信息
4. 按时间或逻辑顺序组织
5. 用自然语言,不要列表式

直接输出合并后的回答(纯文本,不要JSON):
"""

        try:
            merged = self.llm_client.generate(prompt, max_tokens=800, temperature=0.3)
            return merged.strip()
        except Exception as e:
            logger.error("LLM 合并失败: %s,使用第一个片段", e)
            return answers[0] if answers else "合并失败"

    def _format_docs_for_summary(self, docs: List[ArchiveDocument]) -> str:
        """格式化档案为 LLM 可读格式(用于总结).

        Args:
            docs: 档案列表

        Returns:
            格式化后的字符串
        """
        lines = []
        for i, doc in enumerate(docs, 1):
            lines.append(f"[档案{i}] ID: {doc.doc_id}")
            lines.append(f"题名: {doc.title}")
            lines.append(f"时间: {doc.date}")
            # 正文取前1000字(总结需要更多上下文)
            content = doc.content[:1000] if doc.content else ""
            lines.append(f"内容: {content}")
            lines.append("")  # 空行
        return "\n".join(lines)

    def _fallback_summary(
        self,
        dimension: Dimension,
        docs: List[ArchiveDocument],
        query: str,
    ) -> tuple[str, str, List[Citation]]:
        """降级总结:LLM 失败时的简单问答.

        Args:
            dimension: 维度对象
            docs: 档案列表
            query: 用户查询

        Returns:
            (question, answer, sources)
        """
        query_subject = self._extract_query_subject(query)

        # 简单问题
        question = f"{dimension.dimension_name}相关信息是什么?"

        # 简单答案:列出档案题名
        answer = f"关于{query_subject}的{dimension.dimension_name},共检索到{len(docs)}条相关档案:\n"
        answer += "\n".join([f"- {doc.title}" for doc in docs[:10]])
        if len(docs) > 10:
            answer += f"\n...等共{len(docs)}条档案"

        # 简单溯源:每条档案一个 citation
        sources = [
            Citation(
                claim=doc.title,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                evidence=doc.content[:100] if doc.content else "",
                start_pos=-1,
            )
            for doc in docs[:10]  # 最多10条
        ]

        return question, answer, sources

    def _parse_json(self, text: str) -> Optional[Dict]:
        """从 LLM 输出中提取 JSON."""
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


def information_drift(
    dimensions: List[Dimension],
    original_query: str,
    config: Optional[AppConfig] = None,
) -> Generator[DriftBatch, None, None]:
    """信息漂移(函数式接口).

    Args:
        dimensions: 目标维度列表
        original_query: 用户原始查询
        config: 应用配置,可选

    Yields:
        DriftBatch
    """
    service = DriftOrchestratorService(config)
    yield from service.drift(dimensions, original_query)
