"""意图编排层：根据意图类型编排检索单元的执行。

职责：
1. 根据 intent（simple/serial/parallel/multi）编排检索流程
2. serial：在漂移输出阶段应用过滤条件
3. parallel：多单元并发执行，交错漂移
4. multi：聚合统计 + 条件判断 + 决定是否走漂移引擎

架构：
- 意图编排层（本模块）：拆解 query，编排单元间关系
- 统一漂移引擎（unified_engine）：每个检索单元走同一套引擎

关键原则：
- 编排层不关心召回/分组/深挖细节
- 引擎层不关心 query 拆解/单元编排
- 两层分离，职责清晰
"""
from __future__ import annotations

import asyncio
import logging
from typing import Dict, Generator, List, Optional, Tuple

from ...config import AppConfig, get_config
from ...models import (
    ArchiveDocument,
    DriftBatch,
    ExecutionPlan,
    IntentRouterResult,
    QueryPreprocessResult,
    SearchPlan,
)
from .unified_engine import UnifiedSearchEngine

logger = logging.getLogger("documentrag.services.search.intent_orchestrator")


class IntentOrchestrator:
    """意图编排器：根据意图类型编排检索流程。"""

    def __init__(self, config: Optional[AppConfig] = None):
        """初始化。

        Args:
            config: 应用配置
        """
        self.config = config or get_config()
        self.engine = UnifiedSearchEngine(config)

    def orchestrate(
        self,
        preprocess_result: QueryPreprocessResult,
        intent_result: IntentRouterResult,
    ) -> Generator[DriftBatch, None, None]:
        """根据意图编排检索流程。

        Args:
            preprocess_result: 预处理结果
            intent_result: 意图识别结果

        Yields:
            DriftBatch（流式返回）

        分发逻辑：
        - simple: 单检索单元，直接走引擎
        - serial: 串联执行，后单元基于前单元结果（过滤）
        - parallel: 并发执行，交错漂移
        - multi: 聚合统计 + 条件触发
        """
        intent = intent_result.intent
        plan = intent_result.execution_plan

        logger.info(f"意图编排: intent={intent}")

        if intent == "simple":
            yield from self._orchestrate_simple(preprocess_result, plan)
        elif intent == "serial":
            yield from self._orchestrate_serial(preprocess_result, plan)
        elif intent == "parallel":
            yield from self._orchestrate_parallel(preprocess_result, plan)
        elif intent == "multi":
            yield from self._orchestrate_multi(preprocess_result, plan)
        else:
            logger.warning(f"未知意图类型: {intent}，降级为 simple")
            yield from self._orchestrate_simple(preprocess_result, plan)

    def _orchestrate_simple(
        self,
        preprocess_result: QueryPreprocessResult,
        plan: ExecutionPlan,
    ) -> Generator[DriftBatch, None, None]:
        """simple 意图：单检索单元，直接走引擎。

        流程：
        query → 统一引擎 → N轮漂移（明确1轮，笼统N轮）
        """
        logger.info("【simple 编排】单检索单元")

        query = preprocess_result.processed_query

        # 复用预处理已算好的关键词，避免整句 LIKE 召回为空（如"查扈万泰的信息"）
        search_plan = SearchPlan(
            intent="simple",
            keywords=preprocess_result.keywords or [query],
            rewrites=[],
            filters=plan.filters if plan else {},
        )

        # 直接调用统一引擎
        yield from self.engine.search(
            query=query,
            intent="simple",
            plan=search_plan,
            filters=plan.filters if plan else None,
        )

    def _orchestrate_serial(
        self,
        preprocess_result: QueryPreprocessResult,
        plan: ExecutionPlan,
    ) -> Generator[DriftBatch, None, None]:
        """serial 意图：串联执行，后单元基于前单元结果（过滤）。

        流程：
        单元1（"查小李的信息"）→ 统一引擎 → 多维度漂移
            ↓
        单元2（过滤条件"2024年"）→ 作用在每一轮漂移输出

        过滤不影响广度/深度，只在输出时剔除不符合的档案。
        """
        logger.info("【serial 编排】串联执行 + 过滤")

        if not plan.steps or len(plan.steps) < 2:
            logger.warning("serial 意图但 steps 不足，降级为 simple")
            yield from self._orchestrate_simple(preprocess_result, plan)
            return

        # Step 1: 第一个单元（主查询）
        step1 = plan.steps[0]
        query1 = step1.query or preprocess_result.processed_query

        logger.info(f"单元1: {query1}")

        # 执行主查询，获取所有漂移批次
        all_batches = list(self.engine.search(
            query=query1,
            intent="simple",
            filters=step1.filters,
        ))

        # Step 2: 应用过滤条件（从后续 steps 提取）
        filter_conditions = self._extract_serial_filters(plan.steps[1:])

        logger.info(f"过滤条件: {filter_conditions}")

        # Step 3: 对每个批次应用过滤
        for batch in all_batches:
            filtered_docs = self._apply_filters(batch.documents, filter_conditions)

            if not filtered_docs:
                logger.info(f"批次{batch.batch_id}（{batch.dimension_name}）过滤后为空，跳过")
                continue

            # 构造新的 batch（过滤后的档案）
            filtered_batch = DriftBatch(
                batch_id=batch.batch_id,
                dimension_name=batch.dimension_name,
                documents=filtered_docs,
                document_count=len(filtered_docs),
                question=batch.question,
                answer=batch.answer,  # 总结保持不变（TODO: 可根据过滤后档案重新总结）
                sources=batch.sources,
                is_final=batch.is_final,
                metadata={
                    **batch.metadata,
                    "filtered": True,
                    "original_count": batch.document_count,
                    "filter_conditions": filter_conditions,
                },
                # 向后兼容
                summary=batch.summary,
                citations=batch.citations,
            )

            logger.info(
                f"批次{batch.batch_id} 过滤: {batch.document_count} → {len(filtered_docs)}"
            )

            yield filtered_batch

    def _orchestrate_parallel(
        self,
        preprocess_result: QueryPreprocessResult,
        plan: ExecutionPlan,
    ) -> Generator[DriftBatch, None, None]:
        """parallel 意图:多单元并发执行,交错漂移.

        流程:
        单元A("查小李的信息")→ 统一引擎 → 漂移
        单元B("查小王的信息")→ 统一引擎 → 漂移
            ↓
        两个独立执行,谁先出结果先返回谁(交错)

        注意:
        - 每个单元独立维护 memory_pool(不跨单元去重)
        - 共同档案会分别出现在各主体结果中
        """
        from ...models import DriftBatch as DriftBatchModel, Citation

        logger.info("【parallel 编排】并发执行 + 交错漂移")

        if not plan.branches:
            logger.warning("parallel 意图但 branches 为空，降级为 simple")
            yield from self._orchestrate_simple(preprocess_result, plan)
            return

        logger.info(f"检测到 {len(plan.branches)} 个并行分支")

        # 收集所有分支的漂移结果
        all_branch_batches: List[Tuple[str, DriftBatch]] = []

        for branch in plan.branches:
            branch_query = branch.query
            logger.info(f"分支 {branch.branch_id}: {branch_query}")

            # 执行该分支的检索
            branch_batches = list(self.engine.search(
                query=branch_query,
                intent="simple",
                filters=branch.filters,
            ))

            # 如果该分支返回空(数据库没有该主体的档案),构造一个"未找到"batch
            if not branch_batches:
                logger.warning(f"分支 {branch.branch_id} 返回空,构造'未找到'batch")
                empty_batch = DriftBatchModel(
                    batch_id=1,
                    dimension_name="查询结果",
                    documents=[],
                    document_count=0,
                    question=f"数据库中是否有关于'{branch_query}'的档案记录?",
                    answer=f"抱歉,档案库中未找到相关记录。",
                    sources=[],
                    is_final=True,
                    metadata={"reason": "branch_empty"},
                    summary="未找到相关档案",
                    citations=[],
                )
                branch_batches = [empty_batch]

            # 收集该分支的所有 batch(标记分支ID)
            for batch in branch_batches:
                all_branch_batches.append((branch.branch_id, batch))

        # 交错返回（按 batch_id 排序，实现交错效果）
        # 例如：小李-batch1, 小王-batch1, 小李-batch2, 小王-batch2...
        all_branch_batches.sort(key=lambda x: (x[1].batch_id, x[0]))

        # 重新编号 batch_id(全局递增)
        for i, (branch_id, batch) in enumerate(all_branch_batches, 1):
            # 在 dimension_name 前加上分支标识
            new_batch = DriftBatchModel(
                batch_id=i,
                dimension_name=f"{branch_id}-{batch.dimension_name}",
                documents=batch.documents,
                document_count=batch.document_count,
                question=batch.question,
                answer=batch.answer,
                sources=batch.sources,
                is_final=(i == len(all_branch_batches)),
                metadata={
                    **batch.metadata,
                    "branch_id": branch_id,
                    "original_batch_id": batch.batch_id,
                },
                # 向后兼容旧字段
                summary=batch.summary,
                citations=batch.citations,
            )

            logger.info(f"并行漂移: {new_batch.dimension_name} ({new_batch.document_count}条)")

            yield new_batch

    def _orchestrate_multi(
        self,
        preprocess_result: QueryPreprocessResult,
        plan: ExecutionPlan,
    ) -> Generator[DriftBatch, None, None]:
        """multi 意图：聚合统计 + 条件判断 + 决定是否走引擎。

        流程：
        单元1: 聚合统计（不走引擎）→ 返回统计表
            ↓
        条件判断: 筛选满足条件的分组
            ↓
        单元2..N: 对每个分组判断子任务类型
            - 统计/列表类 → 不走引擎，直接返回
            - 信息查询类 → 走引擎，做广度深度漂移

        判断依据：
        - "列出清单"、"统计数量" → 不走引擎
        - "查详细情况"、"了解信息" → 走引擎
        """
        logger.info("【multi 编排】聚合统计 + 条件触发")

        if not plan.states:
            logger.warning("multi 意图但 states 为空，降级为 simple")
            yield from self._orchestrate_simple(preprocess_result, plan)
            return

        # Step 1: 执行聚合统计
        # 这里简化实现：假设第一个 state 是聚合
        first_state = plan.states[0]
        if first_state.action != "aggregate_query":
            logger.warning("multi 第一个 state 不是 aggregate_query，降级")
            yield from self._orchestrate_simple(preprocess_result, plan)
            return

        logger.info(f"执行聚合: group_by={first_state.group_by}")

        # 执行聚合查询（这里需要调用底层的聚合能力）
        # TODO: 实现聚合查询逻辑（目前先 mock）
        aggregation_result = self._execute_aggregation(
            query=preprocess_result.processed_query,
            group_by=first_state.group_by or "zrz",
        )

        # 返回统计结果（作为第一个 batch）
        stats_batch = self._create_stats_batch(aggregation_result)
        yield stats_batch

        # Step 2: 条件判断
        # 找到 condition_branch state
        condition_state = next(
            (s for s in plan.states if s.action == "condition_branch"),
            None
        )

        if not condition_state:
            logger.info("无条件分支，聚合统计结束")
            return

        # 应用条件过滤
        matched_groups = self._apply_condition(
            aggregation_result,
            condition_state.condition,
        )

        logger.info(f"条件过滤: {len(matched_groups)} 个分组满足条件")

        if not matched_groups:
            logger.info("无分组满足条件，结束")
            return

        # Step 3: 对每个满足条件的分组，判断是否走引擎
        # 简化：从 query 判断是否是"信息查询"类
        query = preprocess_result.processed_query
        is_info_query = self._is_information_query(query)

        logger.info(f"子任务类型判断: is_info_query={is_info_query}")

        if not is_info_query:
            # 不走引擎：直接列出清单
            for group in matched_groups:
                list_batch = self._create_list_batch(group)
                yield list_batch
        else:
            # 走引擎：对每个分组做广度深度漂移
            for i, group in enumerate(matched_groups, 1):
                group_query = f"{query} {group['key']}"
                logger.info(f"分组 {i}: {group_query}")

                # 对该分组走引擎
                for batch in self.engine.search(
                    query=group_query,
                    intent="simple",
                ):
                    # 在 dimension_name 前加上分组标识
                    batch.dimension_name = f"{group['key']}-{batch.dimension_name}"
                    yield batch

    def _extract_serial_filters(self, steps: List) -> Dict:
        """从 serial 的后续 steps 提取过滤条件。

        Args:
            steps: 后续步骤列表

        Returns:
            过滤条件字典
        """
        filters = {}

        for step in steps:
            # 从 filters 字段提取
            if step.filters:
                filters.update(step.filters)

            # 从 query 中提取年份
            if step.query:
                import re
                years = re.findall(r'(\d{4})', step.query)
                if years:
                    filters["year"] = years[0]

        return filters

    def _apply_filters(
        self,
        docs: List[ArchiveDocument],
        filters: Dict,
    ) -> List[ArchiveDocument]:
        """对档案列表应用过滤条件。

        Args:
            docs: 档案列表
            filters: 过滤条件

        Returns:
            过滤后的档案列表
        """
        if not filters:
            return docs

        filtered = []

        for doc in docs:
            # 年份过滤
            if "year" in filters:
                year = str(filters["year"])
                if year not in (doc.date or ""):
                    continue

            # time_range 过滤
            if "time_range" in filters:
                time_range = filters["time_range"]
                gte = str(time_range.get("gte", ""))
                lte = str(time_range.get("lte", ""))
                doc_year = (doc.date or "")[:4]  # 取前4位作为年份
                if gte and doc_year < gte:
                    continue
                if lte and doc_year > lte:
                    continue

            # 其他字段过滤（zrz/rm/wh）
            if "zrz" in filters:
                zrz = str(filters["zrz"])
                if zrz not in (doc.metadata.get("zrz", "") or ""):
                    continue

            if "rm" in filters:
                rm = str(filters["rm"])
                if rm not in (doc.metadata.get("rm", "") or ""):
                    continue

            # 通过所有过滤条件
            filtered.append(doc)

        return filtered

    def _execute_aggregation(
        self,
        query: str,
        group_by: str,
    ) -> List[Dict]:
        """执行聚合查询（简化实现）。

        TODO: 实现真正的聚合查询逻辑

        Args:
            query: 查询
            group_by: 分组字段

        Returns:
            聚合结果列表
        """
        # Mock 实现
        logger.warning("聚合查询使用 mock 数据（TODO: 实现真正的聚合）")
        return [
            {"key": "财务部", "count": 65},
            {"key": "人事部", "count": 45},
            {"key": "技术部", "count": 120},
        ]

    def _apply_condition(
        self,
        aggregation_result: List[Dict],
        condition: str,
    ) -> List[Dict]:
        """应用条件过滤聚合结果。

        Args:
            aggregation_result: 聚合结果
            condition: 条件表达式（如 "count > 50"）

        Returns:
            满足条件的分组
        """
        if not condition:
            return aggregation_result

        # 简单解析条件（支持 "count > N" 格式）
        import re
        match = re.search(r'count\s*>\s*(\d+)', condition)
        if match:
            threshold = int(match.group(1))
            return [g for g in aggregation_result if g.get("count", 0) > threshold]

        return aggregation_result

    def _is_information_query(self, query: str) -> bool:
        """判断是否是"信息查询"类任务。

        Args:
            query: 查询文本

        Returns:
            True if 信息查询类
        """
        # 简单规则判断
        info_keywords = ["查", "详细", "情况", "信息", "了解", "调查"]
        list_keywords = ["列出", "清单", "明细", "统计", "数量", "多少"]

        has_info = any(kw in query for kw in info_keywords)
        has_list = any(kw in query for kw in list_keywords)

        return has_info and not has_list

    def _create_stats_batch(self, aggregation_result: List[Dict]) -> DriftBatch:
        """创建统计结果 batch。"""
        summary = "聚合统计结果:\n" + "\n".join([
            f"- {g['key']}: {g['count']}条"
            for g in aggregation_result
        ])

        return DriftBatch(
            batch_id=0,
            dimension_name="统计汇总",
            documents=[],
            document_count=0,
            question="各分组的统计结果是什么?",
            answer=summary,
            sources=[],
            is_final=False,
            metadata={"type": "aggregation", "result": aggregation_result},
            # 向后兼容
            summary=summary,
            citations=[],
        )

    def _create_list_batch(self, group: Dict) -> DriftBatch:
        """创建清单 batch（不走引擎）。"""
        summary = f"{group['key']} 档案清单(共{group['count']}条)"

        return DriftBatch(
            batch_id=group.get("batch_id", 1),
            dimension_name=f"{group['key']}-清单",
            documents=[],
            document_count=group.get("count", 0),
            question=f"{group['key']}有哪些档案?",
            answer=summary,
            sources=[],
            is_final=False,
            metadata={"type": "list", "group": group},
            # 向后兼容
            summary=summary,
            citations=[],
        )


def orchestrate_search(
    preprocess_result: QueryPreprocessResult,
    intent_result: IntentRouterResult,
    config: Optional[AppConfig] = None,
) -> Generator[DriftBatch, None, None]:
    """意图编排（函数式接口）。

    Args:
        preprocess_result: 预处理结果
        intent_result: 意图识别结果
        config: 应用配置，可选

    Yields:
        DriftBatch
    """
    orchestrator = IntentOrchestrator(config)
    yield from orchestrator.orchestrate(preprocess_result, intent_result)
