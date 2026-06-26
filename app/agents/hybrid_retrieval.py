"""Hybrid Retrieval Agent - 混合检索Agent。

功能：
根据Intent Router生成的execution_plan执行检索：
- single_shot: 单次混合检索
- sequential: 串联多步检索（前序结果约束后序）
- parallel: 并联多路检索（结果合并）
- workflow: 工作流检索（状态机控制）

输入：ExecutionPlan + vectors + keywords
输出：RetrievalResult
"""
from __future__ import annotations

import concurrent.futures
import logging
from typing import Any, Dict, List, Optional

from ..models import (
    ArchiveDocument,
    ExecutionPlan,
    HybridRetrievalResult,
)

logger = logging.getLogger("documentrag.agents.hybrid_retrieval")


class HybridRetrievalAgent:
    """混合检索Agent - execution_plan驱动的检索执行器。"""

    def __init__(self, breadth_searcher=None, config=None):
        """初始化。

        Args:
            breadth_searcher: 广度检索器
            config: 配置
        """
        self._breadth_searcher = breadth_searcher
        self._config = config

    @property
    def config(self):
        """懒加载配置。"""
        if self._config is None:
            from ..config import get_config
            self._config = get_config()
        return self._config

    @property
    def breadth_searcher(self):
        """懒加载广度检索器。"""
        if self._breadth_searcher is None:
            from ..services.search.breadth import BreadthSearcher
            self._breadth_searcher = BreadthSearcher(self.config)
        return self._breadth_searcher

    @property
    def depth_searcher(self):
        """懒加载深度检索器(顺藤摸瓜),复用 breadth 实例。"""
        if getattr(self, "_depth_searcher", None) is None:
            from ..services.search.depth import DepthSearcher
            self._depth_searcher = DepthSearcher(self.config, breadth=self.breadth_searcher)
        return self._depth_searcher

    @property
    def expander(self):
        """懒加载查询扩展器(同义词/繁简/旧称),用于"求全"召回。"""
        if getattr(self, "_expander", None) is None:
            from ..services.search.expand import QueryExpander
            self._expander = QueryExpander(self.config.search.synonym_dict_path)
        return self._expander

    def retrieve(
        self,
        execution_plan: ExecutionPlan,
        vectors: List[List[float]],
        keywords: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> HybridRetrievalResult:
        """执行检索。

        Args:
            execution_plan: 执行计划
            vectors: 查询向量
            keywords: 关键词
            metadata: 额外元数据

        Returns:
            HybridRetrievalResult
        """
        plan_type = execution_plan.type

        if plan_type == "single_shot":
            return self._execute_single_shot(execution_plan, vectors, keywords)
        elif plan_type == "sequential":
            return self._execute_sequential(execution_plan, vectors, keywords)
        elif plan_type == "parallel":
            return self._execute_parallel(execution_plan, vectors, keywords)
        elif plan_type == "workflow":
            return self._execute_workflow(execution_plan, vectors, keywords)
        else:
            logger.warning(f"未知的execution_plan类型: {plan_type}，降级为single_shot")
            return self._execute_single_shot(execution_plan, vectors, keywords)

    def _execute_single_shot(
        self,
        execution_plan: ExecutionPlan,
        vectors: List[List[float]],
        keywords: List[str]
    ) -> HybridRetrievalResult:
        """执行单次检索策略。"""
        query = execution_plan.query
        filters = execution_plan.filters
        config = execution_plan.retrieval_config

        top_k = config.get("top_k", 5)

        # 调用底层混合检索
        documents = self._hybrid_search(
            query=query,
            vectors=vectors,
            keywords=keywords,
            filters=filters,
            top_k=top_k
        )

        return HybridRetrievalResult(
            documents=documents,
            strategy="single_shot",
            retrieval_metadata={
                "retrieved_count": len(documents),
                "top_k": top_k
            }
        )

    def _execute_sequential(
        self,
        execution_plan: ExecutionPlan,
        vectors: List[List[float]],
        keywords: List[str]
    ) -> HybridRetrievalResult:
        """执行串联检索策略：多步骤顺序执行，结果传递。

        失败回滚:某步检索失败时,不让整个流程崩溃——停止后续步骤,
        在 retrieval_metadata 标记失败点(failed_step/error),返回已成功步骤累积的结果。
        """
        steps = execution_plan.steps
        context = {}  # 存储中间变量
        step_results = []
        all_documents = []
        seen_ids = set()
        failed_step = None  # 失败点(step_id);None 表示全部成功
        failed_error = None
        step_docs = []

        for step in sorted(steps, key=lambda s: s.step_id):
            step_id = step.step_id
            action = step.action

            # 构建过滤条件
            filters = dict(step.filters)

            # 如果依赖前序结果,提取档号约束(作为独立参数传递)
            restrict_ids = None
            if step.input_from and step.input_from in context:
                prev_docs = context[step.input_from]
                restrict_ids = [doc.doc_id for doc in prev_docs if doc.doc_id]

            # 执行当前步骤的检索(失败回滚:单步异常不冒泡,停止后续步骤)
            try:
                if action in ["retrieve", "filter_retrieve"]:
                    step_docs = self._hybrid_search(
                        query=step.query,
                        vectors=vectors,
                        keywords=keywords,
                        filters=filters,
                        top_k=step.top_k,
                        restrict_ids=restrict_ids
                    )
                elif action == "extract_attachments":
                    # 提取附件（占位实现）
                    step_docs = context.get(step.input_from, [])
                else:
                    step_docs = []
                step_status = "completed"
            except Exception as e:
                failed_step = step_id
                failed_error = str(e)
                logger.warning(f"⚠️ 串联第{step_id}步失败: {e},停止后续步骤,返回已成功部分")
                step_results.append({
                    "step_id": step_id,
                    "action": action,
                    "query": step.query,
                    "status": "failed",
                    "error": str(e),
                    "retrieved_count": 0,
                    "doc_ids": []
                })
                break

            # 保存结果到上下文
            if step.output_variable:
                context[step.output_variable] = step_docs

            # 记录步骤结果
            step_results.append({
                "step_id": step_id,
                "action": action,
                "query": step.query,
                "status": step_status,
                "retrieved_count": len(step_docs),
                "doc_ids": [doc.doc_id for doc in step_docs]
            })

            # 收集所有文档（去重）
            for doc in step_docs:
                if doc.doc_id not in seen_ids:
                    seen_ids.add(doc.doc_id)
                    all_documents.append(doc)

        # 返回最终步骤的结果
        final_docs = step_docs if steps else []

        # 顺藤摸瓜深挖:仅在串联步骤全部成功时进行(失败回滚场景下跳过)
        depth_trace = []
        if steps and failed_step is None:
            from ..models import SearchPlan
            last_step = sorted(steps, key=lambda s: s.step_id)[-1]
            depth_plan = SearchPlan(intent="serial", keywords=keywords,
                                    filters=dict(last_step.filters))
            try:
                deep_docs, depth_trace = self.depth_searcher.search(
                    depth_plan, query=last_step.query, top_k=last_step.top_k
                )
                for doc in deep_docs:
                    if doc.doc_id not in seen_ids:
                        seen_ids.add(doc.doc_id)
                        all_documents.append(doc)
            except Exception as e:
                logger.warning(f"深度检索失败,仅返回串联结果: {e}")

        return HybridRetrievalResult(
            documents=all_documents if all_documents else final_docs,
            strategy="sequential",
            retrieval_metadata={
                "total_steps": len(steps),
                "completed_steps": len([r for r in step_results if r.get("status") == "completed"]),
                "failed_step": failed_step,
                "error": failed_error,
                "rolled_back": failed_step is not None,
                "final_count": len(all_documents),
                "depth_trace": depth_trace
            },
            step_results=step_results
        )

    def _execute_parallel(
        self,
        execution_plan: ExecutionPlan,
        vectors: List[List[float]],
        keywords: List[str]
    ) -> HybridRetrievalResult:
        """执行并联检索策略：多路并行执行，结果合并。"""
        branches = execution_plan.branches
        merge_strategy = execution_plan.merge_strategy
        deduplication = execution_plan.deduplication
        post_filters = execution_plan.post_filters
        final_top_k = execution_plan.final_top_k

        # 并发执行各分支检索
        branch_results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(branches)) as executor:
            futures = []
            for branch in branches:
                future = executor.submit(
                    self._hybrid_search,
                    query=branch.query,
                    vectors=vectors,
                    keywords=keywords,
                    filters=branch.filters,
                    top_k=branch.top_k
                )
                futures.append((branch.branch_id, future))

            # 收集各分支结果
            for branch_id, future in futures:
                try:
                    branch_results[branch_id] = future.result()
                except Exception as e:
                    logger.error(f"分支{branch_id}检索失败: {e}")
                    branch_results[branch_id] = []

        # 合并策略
        if merge_strategy == "union":
            # 并集：合并所有结果
            merged_docs = []
            for docs in branch_results.values():
                merged_docs.extend(docs)
        elif merge_strategy == "intersection":
            # 交集：只保留在所有分支都出现的文档
            merged_docs = self._intersect_documents(list(branch_results.values()))
        else:
            merged_docs = []

        # 去重 + 多分支命中加权:命中分支越多的档案优先级越高
        # (deduplication 关闭时仍按命中次数加权,但不去重)
        merged_docs = self._merge_with_hit_weight(
            list(branch_results.values()), merged_docs, deduplicate=deduplication
        )

        # 应用后置过滤器:按题名+正文文本匹配剔除(exclude 为词列表)
        if post_filters.get("exclude"):
            merged_docs = self._apply_exclude_filters(merged_docs, post_filters["exclude"])

        # 按加权后的得分截取TOP-K(_merge_with_hit_weight 已排序)
        merged_docs = merged_docs[:final_top_k]

        return HybridRetrievalResult(
            documents=merged_docs,
            strategy="parallel",
            retrieval_metadata={
                "total_branches": len(branches),
                "branch_counts": {bid: len(docs) for bid, docs in branch_results.items()},
                "merged_count": len(merged_docs),
                "merge_strategy": merge_strategy
            }
        )

    def _execute_workflow(
        self,
        execution_plan: ExecutionPlan,
        vectors: List[List[float]],
        keywords: List[str]
    ) -> HybridRetrievalResult:
        """执行工作流检索策略：状态图驱动(状态机 + 动态分支 + 循环)。

        multi 核心能力(对照客户表):
        - 状态机:每个 state 维护状态(pending→running→completed/failed),按状态图推进
        - 动态分支:condition_branch 算条件→真跳 on_true、假跳 on_false(决定走哪条动作线)
        - 循环:loop_retrieve 对 loop_over(如各满足条件的分组)逐对象执行检索
        - 聚合:aggregate_query 按字段分组计数
        - 终点:list_export 产出清单(导出 Excel 留占位)
        - 防失控:状态跳转步数上限,防死循环
        """
        states = execution_plan.states
        state_map = {s.state_id: s for s in states}
        context: Dict[str, Any] = {}      # 工作流上下文(变量名→值)
        aggregation: Dict[str, Any] = {}  # 聚合结果(供答案层展示)
        execution_log = []
        state_status = {s.state_id: "pending" for s in states}

        max_hops = 20  # 防死循环:状态跳转上限
        current_id = states[0].state_id if states else None
        hops = 0
        final_result: List[ArchiveDocument] = []
        export_payload = None  # list_export 产出的清单

        while current_id and current_id != "end" and hops < max_hops:
            hops += 1
            state = state_map.get(current_id)
            if state is None:
                logger.warning(f"工作流跳转到不存在的状态[{current_id}],终止")
                break
            state_status[current_id] = "running"
            self._report_progress(current_id, hops, len(states))
            next_id = None
            try:
                action = state.action
                if action == "retrieve":
                    result = self._hybrid_search(
                        query=state.query, vectors=vectors, keywords=keywords,
                        filters=state.filters, top_k=50,
                    )
                elif action == "aggregate_query":
                    input_docs = context.get(state.input_from, [])
                    groups = self._aggregate_by_field(input_docs, state.group_by or "zrz")
                    aggregation = {
                        "group_by": state.group_by or "zrz",
                        "function": state.aggregate_function or "count",
                        "groups": groups,
                        "counts": {k: len(v) for k, v in groups.items()},
                    }
                    context["__aggregation__"] = aggregation
                    result = input_docs
                elif action == "condition_branch":
                    # 动态分支:算条件→决定跳 on_true / on_false(真正的路线分叉)
                    agg = context.get("__aggregation__", aggregation)
                    matched_groups = self._match_groups(agg, state.condition)
                    context["__matched_groups__"] = matched_groups
                    cond_true = len(matched_groups) > 0
                    result = [d for docs in matched_groups.values() for d in docs]
                    next_id = state.on_true if cond_true else state.on_false
                    execution_log.append({
                        "state_id": current_id, "action": action, "status": "completed",
                        "condition": state.condition, "condition_met": cond_true,
                        "matched_group_count": len(matched_groups),
                        "next": next_id,
                    })
                    state_status[current_id] = "completed"
                    if state.output_variable:
                        context[state.output_variable] = result
                    current_id = next_id
                    continue
                elif action == "loop_retrieve":
                    # 循环:对 loop_over 的每个对象(如每个满足条件的分组)逐个检索清单
                    loop_source = context.get(state.loop_over, {}) if state.loop_over else {}
                    if not isinstance(loop_source, dict):
                        loop_source = {}
                    looped_docs = []
                    loop_log = []
                    for group_key, group_docs in loop_source.items():
                        # 该分组已检索到的文档即其清单(此处直接采用,亦可二次检索细化)
                        looped_docs.extend(group_docs)
                        loop_log.append({"group": group_key, "count": len(group_docs)})
                    result = looped_docs
                    execution_log.append({
                        "state_id": current_id, "action": action, "status": "completed",
                        "loop_count": len(loop_log), "loops": loop_log,
                        "result_count": len(result),
                    })
                    state_status[current_id] = "completed"
                    if state.output_variable:
                        context[state.output_variable] = result
                    current_id = self._next_sequential(states, current_id)
                    continue
                elif action == "list_export":
                    # 终点:产出清单;导出 Excel 留占位
                    input_docs = context.get(state.input_from, []) or final_result
                    export_payload = {
                        "list": [{"doc_id": d.doc_id, "title": d.title, "date": d.date}
                                 for d in input_docs],
                        "count": len(input_docs),
                        "export_pending": True,   # 导出占位:本期不真生成 Excel
                        "export_format": state.format or "xlsx",
                    }
                    result = input_docs
                else:
                    result = context.get(state.input_from, []) if state.input_from else []

                if state.output_variable:
                    context[state.output_variable] = result
                state_status[current_id] = "completed"
                execution_log.append({
                    "state_id": current_id, "action": action, "status": "completed",
                    "result_count": len(result) if isinstance(result, list) else 0,
                })
                # 顺序推进到下一个状态(显式 on_true 已在分支内 continue)
                current_id = state.on_true or self._next_sequential(states, current_id)
            except Exception as e:
                state_status[current_id] = "failed"
                logger.warning(f"⚠️ 工作流状态[{current_id}]失败: {e},终止")
                execution_log.append({
                    "state_id": current_id, "action": action, "status": "failed", "error": str(e),
                })
                break

        if hops >= max_hops:
            logger.warning(f"工作流达到跳转上限{max_hops},强制终止(疑似死循环)")

        # 最终文档:优先取最后一个成功状态的输出
        for state in reversed(states):
            if state_status.get(state.state_id) == "completed" and state.output_variable:
                val = context.get(state.output_variable)
                if isinstance(val, list) and val:
                    final_result = val
                    break

        return HybridRetrievalResult(
            documents=final_result,
            strategy="workflow",
            retrieval_metadata={
                "total_states": len(states),
                "executed_states": len(execution_log),
                "state_status": state_status,
                "aggregation": aggregation.get("counts", {}),
                "aggregation_group_by": aggregation.get("group_by"),
                "export": export_payload,
                "hops": hops,
            },
            step_results=execution_log
        )

    def _report_progress(self, current_state: str, current_hop: int, total: int) -> None:
        """通过实例回调上报工作流进度(异步任务用;无回调时静默)。"""
        cb = getattr(self, "_progress_cb", None)
        if cb:
            try:
                cb({"current_state": current_state, "hop": current_hop, "total_states": total})
            except Exception:
                pass

    @staticmethod
    def _next_sequential(states, current_id: str) -> Optional[str]:
        """返回状态列表里 current_id 的下一个状态 id;到末尾返回 'end'。"""
        ids = [s.state_id for s in states]
        try:
            i = ids.index(current_id)
        except ValueError:
            return "end"
        return ids[i + 1] if i + 1 < len(ids) else "end"

    def _aggregate_by_field(self, documents: List[ArchiveDocument], field: str) -> Dict[str, List[ArchiveDocument]]:
        """按字段对文档分组(分组计数的基础)。

        field 取自表字段:zrz(责任者)/cwsj(时间,取年份)/rm(人名)/wh(文号)。
        值从 doc.metadata(原始行)读取,缺失归入"未知"。
        """
        groups: Dict[str, List[ArchiveDocument]] = {}
        for doc in documents:
            raw = (doc.metadata or {}).get(field)
            if field == "cwsj":
                # 时间字段按年份分组
                import re as _re
                text = str(raw or doc.date or "")
                m = _re.search(r"(\d{4})", text)
                key = m.group(1) if m else "未知"
            else:
                key = str(raw).strip() if raw else "未知"
            groups.setdefault(key, []).append(doc)
        return groups

    def _match_groups(self, aggregation: Dict[str, Any], condition: str) -> Dict[str, List[ArchiveDocument]]:
        """动态分支判断:返回满足条件(如 count > 50)的分组 {组值: 文档列表}。

        返回分组(而非扁平文档),供后续循环逐组处理。无法解析条件时返回全部分组。
        """
        groups = aggregation.get("groups", {})
        if not groups:
            return {}
        import re as _re
        m = _re.search(r"(count|数量)\s*(>=|<=|>|<|==)\s*(\d+)", condition or "")
        if not m:
            return dict(groups)  # 条件无法解析 → 全部分组
        op, threshold = m.group(2), int(m.group(3))
        ops = {
            ">": lambda c: c > threshold, "<": lambda c: c < threshold,
            ">=": lambda c: c >= threshold, "<=": lambda c: c <= threshold,
            "==": lambda c: c == threshold,
        }
        keep = ops.get(op, lambda c: True)
        return {k: docs for k, docs in groups.items() if keep(len(docs))}

    def _hybrid_search(
        self,
        query: str,
        vectors: List[List[float]],
        keywords: List[str],
        filters: Dict[str, Any],
        top_k: int,
        restrict_ids: Optional[List[str]] = None
    ) -> List[ArchiveDocument]:
        """底层混合检索：向量+关键词+全文混合检索，融合重排（带多级降级策略）。

        求"全"：用 QueryExpander 把查询扩成等价变体(繁简/旧称纪年/同义词表),
        作为 rewrites 一并交给 breadth 多查询召回,提升召回覆盖。
        """
        from ..models import SearchPlan

        # 同义词/繁简/旧称扩展:产出等价查询变体(含原查询),去重
        try:
            variants = self.expander.expand(query, keywords)
        except Exception as e:
            logger.warning(f"查询扩展失败,仅用原查询: {e}")
            variants = [query]
        rewrites = [v for v in variants if v and v != query]

        plan = SearchPlan(
            intent="simple",
            keywords=keywords,
            rewrites=rewrites,
            filters=filters
        )

        # Level 1: 标准混合检索
        try:
            docs = self.breadth_searcher.search(
                plan,
                query=query,
                top_k=top_k,
                restrict_ids=restrict_ids
            )
            if docs:
                logger.info(f"✅ 混合检索成功，返回{len(docs)}条结果")
                return docs
            else:
                logger.warning("混合检索返回空结果，尝试降级策略")
        except Exception as e:
            logger.warning(f"⚠️ 混合检索失败: {e}，尝试降级策略")

        # Level 2: 仅向量检索（如果有向量）
        if vectors:
            try:
                docs = self._vector_search_only(query, vectors, top_k)
                if docs:
                    logger.info(f"✅ 向量检索降级成功，返回{len(docs)}条结果")
                    return docs
            except Exception as e:
                logger.warning(f"⚠️ 向量检索降级失败: {e}")

        # Level 3: 仅关键词检索
        if keywords:
            try:
                docs = self._keyword_search_only(keywords, top_k)
                if docs:
                    logger.info(f"✅ 关键词检索降级成功，返回{len(docs)}条结果")
                    return docs
            except Exception as e:
                logger.warning(f"⚠️ 关键词检索降级失败: {e}")

        # Level 4: 全部失败，返回空列表
        logger.error("❌ 所有检索策略均失败，返回空结果")
        return []

    def _vector_search_only(
        self,
        query: str,
        vectors: List[List[float]],
        top_k: int
    ) -> List[ArchiveDocument]:
        """仅使用向量检索（降级策略Level 2）。"""
        if not vectors or not vectors[0]:
            return []

        try:
            from ..db import get_connection
            from ..llm import to_sql_vector

            vector_sql = to_sql_vector(vectors[0])
            table = self.config.seekdb.table

            # 仅向量检索SQL(用配置的表名和正确字段名vector)
            sql = f"""
                SELECT wjjdh, ztm, content, cwsj,
                       l2_distance(vector, {vector_sql}) as vec_dist
                FROM {table}
                WHERE vector IS NOT NULL
                ORDER BY vec_dist ASC
                LIMIT %s
            """

            with get_connection(self.config.seekdb) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, (top_k,))
                    rows = cursor.fetchall()

            documents = []
            for row in rows:
                # 将距离转换为得分（距离越小得分越高）
                distance = float(row.get("vec_dist", 1.0))
                score = 1.0 / (1.0 + distance) if distance >= 0 else 0.5

                doc = ArchiveDocument(
                    doc_id=str(row.get("wjjdh", "")),
                    title=str(row.get("ztm", "")),
                    content=str(row.get("content", ""))[:500],
                    date=str(row.get("cwsj", "")),
                    metadata=dict(row),
                    score=score
                )
                documents.append(doc)

            return documents
        except Exception as e:
            logger.error(f"向量检索失败: {e}")
            return []

    def _keyword_search_only(
        self,
        keywords: List[str],
        top_k: int
    ) -> List[ArchiveDocument]:
        """仅使用关键词检索（降级策略Level 3）。"""
        if not keywords:
            return []

        try:
            from ..db import get_connection

            table = self.config.seekdb.table

            # 构建关键词LIKE查询
            like_clauses = []
            params = []
            for kw in keywords[:5]:  # 最多5个关键词
                like_clauses.append("(ztm LIKE %s OR content LIKE %s)")
                escaped_kw = kw.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')
                params.extend([f"%{escaped_kw}%", f"%{escaped_kw}%"])

            where_clause = " OR ".join(like_clauses)

            sql = f"""
                SELECT wjjdh, ztm, content, cwsj
                FROM {table}
                WHERE {where_clause}
                LIMIT %s
            """
            params.append(top_k)

            with get_connection(self.config.seekdb) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, params)
                    rows = cursor.fetchall()

            documents = []
            for row in rows:
                # 简单评分：匹配的关键词数量
                title = str(row.get("ztm", ""))
                content = str(row.get("content", ""))
                match_count = sum(1 for kw in keywords if kw in title or kw in content)
                score = min(match_count / len(keywords), 1.0)

                doc = ArchiveDocument(
                    doc_id=str(row.get("wjjdh", "")),
                    title=title,
                    content=content[:500],
                    date=str(row.get("cwsj", "")),
                    metadata=dict(row),
                    score=score
                )
                documents.append(doc)

            # 按得分排序
            documents.sort(key=lambda d: d.score, reverse=True)

            return documents
        except Exception as e:
            logger.error(f"关键词检索失败: {e}")
            return []

    def _intersect_documents(self, branches: List[List[ArchiveDocument]]) -> List[ArchiveDocument]:
        """交集：只保留在所有分支中都出现的文档。"""
        if not branches:
            return []

        # 提取所有分支的文档ID集合
        id_sets = [{d.doc_id for d in branch if d.doc_id} for branch in branches]

        # 计算交集
        common_ids = set.intersection(*id_sets) if id_sets else set()

        # 从第一个分支中提取交集文档
        result = []
        seen = set()
        for doc in branches[0]:
            if doc.doc_id in common_ids and doc.doc_id not in seen:
                seen.add(doc.doc_id)
                result.append(doc)

        return result

    def _deduplicate_by_doc_id(self, documents: List[ArchiveDocument]) -> List[ArchiveDocument]:
        """按文档ID去重。"""
        seen = set()
        result = []
        for doc in documents:
            if doc.doc_id and doc.doc_id not in seen:
                seen.add(doc.doc_id)
                result.append(doc)
        return result

    def _merge_with_hit_weight(
        self,
        branch_doc_lists: List[List[ArchiveDocument]],
        merged_docs: List[ArchiveDocument],
        deduplicate: bool = True,
        hit_weight: float = 0.2,
    ) -> List[ArchiveDocument]:
        """多分支命中加权:命中分支越多的档案,排序优先级越高。

        客户"并联-优先级"要求:同一档案被多个分支命中,说明更相关,应排前面。
        加权分 = 原 score + (命中分支数 - 1) * hit_weight,按加权分降序。

        Args:
            branch_doc_lists: 各分支各自的文档列表(用于统计命中分支数)
            merged_docs: 已按 union/intersection 合并的文档(待排序/去重)
            deduplicate: 是否按档号去重
            hit_weight: 每多命中一个分支的加权增量
        """
        # 统计每个档号命中了多少个分支
        hit_count: Dict[str, int] = {}
        for branch in branch_doc_lists:
            for doc_id in {d.doc_id for d in branch if d.doc_id}:
                hit_count[doc_id] = hit_count.get(doc_id, 0) + 1

        docs = self._deduplicate_by_doc_id(merged_docs) if deduplicate else merged_docs

        # 计算加权分并排序(原地更新 doc.score,体现命中加权)
        for doc in docs:
            hits = hit_count.get(doc.doc_id, 1)
            doc.score = doc.score + (hits - 1) * hit_weight
            doc.metadata = dict(doc.metadata or {})
            doc.metadata["branch_hits"] = hits  # 命中分支数,供调试/展示
        # 先按加权分,同分时命中分支数多的优先(确保"多分支命中"真正排前)
        docs.sort(key=lambda d: (d.score, d.metadata.get("branch_hits", 1)), reverse=True)
        return docs

    def _apply_exclude_filters(
        self,
        documents: List[ArchiveDocument],
        exclude_terms: List[str]
    ) -> List[ArchiveDocument]:
        """应用排除过滤器:题名或正文含任一排除词的文档剔除。"""
        if not exclude_terms:
            return documents
        result = []
        for doc in documents:
            text = (doc.title or "") + (doc.content or "")
            if not any(term and term in text for term in exclude_terms):
                result.append(doc)
        return result
