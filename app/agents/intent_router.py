"""Intent Router Agent - 意图路由Agent (基于 AgentScope 2.0)。

功能：
1. 意图识别：判断查询属于simple/serial/parallel/multi哪种类型
2. Query分解：根据意图类型分解查询
3. 生成执行计划：输出详细的ExecutionPlan

输入：QueryPreprocessResult
输出：IntentRouterResult (包含intent、confidence、execution_plan)

技术栈：AgentScope 2.0 ReActAgent
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseAgentScopeAgent
from ..models import (
    ExecutionPlan,
    ExecutionPlanBranch,
    ExecutionPlanStep,
    ExecutionPlanWorkflowState,
    IntentRouterResult,
    QueryPreprocessResult,
)

logger = logging.getLogger("documentrag.agents.intent_router")

# 意图识别Prompt（结构化输出：意图 + 拆解，供执行层直接使用）
INTENT_PROMPT = """你是档案检索意图分析专家。把用户查询解析为 JSON,只输出 JSON,不要解释。
字段:
- intent: simple(单条件直查) / serial(先…再…,步骤依赖) / parallel(或/和/排除,并行) / multi(统计/若…则,组合)
- confidence: 0.0-1.0 置信度
- reasoning: 判断理由(引用查询中的关键词)
- keywords: 2-5个核心关键词
- entities: 人名/机构/事件 数组
- filters: {{"zrz":责任者, "rm":人名, "time_range":{{"gte":起,"lte":止}}, "exclude":[排除词]}},识别不到就空
- rewrites: 同义/旧称改写后的等价查询数组
- set_op: 仅 parallel 时给,union(或/任一满足) | intersect(和/同时满足),默认 union
- steps: serial/parallel/multi 时给,≤3步,每步 {{"id":1,"query":"","mode":"serial|parallel","depends_on":null,"condition":"","exclude":[]}}

用户查询: "{query}"

输出JSON:
"""


class IntentRouterAgent(BaseAgentScopeAgent):
    """意图路由Agent (基于 AgentScope 2.0)。"""

    agent_name = "IntentRouter"
    system_prompt = INTENT_PROMPT.replace("{query}", "[[USER_QUERY]]")  # placeholder,实际query在消息里
    max_iters = 1

    def __init__(self, llm_client=None):
        """初始化。

        Args:
            llm_client: 兼容旧接口,实际不用(AgentScope自己管理model)
        """
        super().__init__()
        self._llm_struct = None  # 缓存最近一次 LLM 结构化输出(steps/set_op/filters/rewrites)
        self._legacy_llm_client = llm_client  # 保留兼容性,不实际使用

    def route(self, preprocess_result: QueryPreprocessResult) -> IntentRouterResult:
        """路由决策：意图识别 + Query分解 + 生成执行计划。

        Args:
            preprocess_result: Query预处理结果

        Returns:
            IntentRouterResult
        """
        # 同步包装异步调用(保持外部接口兼容)
        return asyncio.run(self.route_async(preprocess_result))

    async def route_async(self, preprocess_result: QueryPreprocessResult) -> IntentRouterResult:
        """路由决策(异步版本)。"""
        query = preprocess_result.processed_query

        # 步骤1: 意图识别
        intent, confidence, reasoning = await self._recognize_intent_async(query)

        # 步骤2: Query分解与执行计划生成
        execution_plan = self._generate_execution_plan(
            intent=intent,
            query=query,
            entities=preprocess_result.entities,
            keywords=preprocess_result.keywords
        )

        # 步骤3: 构建分解追踪信息
        decomposition_trace = {
            "original_query": preprocess_result.preprocessing_trace.get("original_query", query),
            "intent_reasoning": reasoning,
            "entity_extraction": preprocess_result.entities,
            "execution_plan_type": execution_plan.type
        }

        return IntentRouterResult(
            intent=intent,
            confidence=confidence,
            execution_plan=execution_plan,
            decomposition_trace=decomposition_trace
        )

    async def _recognize_intent_async(self, query: str) -> Tuple[str, float, str]:
        """意图识别：规则优先 + AgentScope ReActAgent补充。

        优化策略：
        - 规则识别置信度高（>0.8）时，直接返回，跳过Agent调用
        - 95%的查询可以节省200-500ms

        Returns:
            (intent, confidence, reasoning)
        """
        # 步骤1: 规则匹配（快速，5ms）
        self._llm_struct = None  # 清空上次缓存,避免跨查询串用
        rule_intent, rule_score = self._rule_based_intent(query)

        # 优化：规则置信度高时，直接返回，跳过Agent
        # rule_score >= 4表示匹配了2个以上的强模式，置信度高
        if rule_score >= 4:
            confidence = min(0.85 + rule_score * 0.05, 0.95)  # 0.85-0.95之间
            logger.info(f"✅ 规则识别置信度高（{confidence:.2f}），跳过AgentScope调用")
            return rule_intent, confidence, f"规则高置信度匹配为{rule_intent}（得分{rule_score}）"

        # 步骤2: AgentScope Agent识别（精确但慢，200-500ms）
        agent_intent, agent_confidence, reasoning = await self._agentscope_intent(query)

        # 步骤3: 综合判断
        if agent_confidence > 0.8:
            # Agent置信度高，使用Agent结果
            return agent_intent, agent_confidence, reasoning
        elif rule_score > 0:
            # 规则有明确匹配
            return rule_intent, 0.9, f"规则匹配识别为{rule_intent}"
        else:
            # 都不确定，使用Agent结果或默认simple
            return agent_intent or "simple", agent_confidence or 0.5, reasoning or "默认简单意图"

    async def _agentscope_intent(self, query: str) -> Tuple[Optional[str], float, str]:
        """基于 AgentScope Agent 的意图识别(重试逻辑复用基类)。

        Returns:
            (intent, confidence, reasoning)
        """
        result = await self._chat_json_async(f"classify intent: {query}")
        if not result:
            return None, 0.0, ""

        intent = result.get("intent", "simple")
        confidence = float(result.get("confidence", 0.5))
        reasoning = result.get("reasoning", "")
        keywords = result.get("keywords", [])

        # 验证intent有效性
        if intent not in ["simple", "serial", "parallel", "multi"]:
            intent = "simple"

        # 缓存完整结构化输出,供 _generate_execution_plan 消费(steps/set_op/filters/rewrites)
        self._llm_struct = result

        # 扩展reasoning，包含识别到的关键词
        if keywords:
            reasoning += f"，关键操作词：{', '.join(keywords)}"

        return intent, confidence, reasoning

    def _rule_based_intent(self, query: str) -> Tuple[str, float]:
        """基于规则的意图识别。

        Returns:
            (intent, score)
        """
        scores = {
            "simple": 0,
            "serial": 0,
            "parallel": 0,
            "multi": 0
        }

        # serial关键词
        serial_patterns = [
            r"先.*再", r"首先.*然后", r"第一步.*第二步",
            r"接下来", r"之后", r"在.*基础上", r"从中.*筛选"
        ]
        for pattern in serial_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                scores["serial"] += 2

        # parallel关键词
        parallel_patterns = [
            r".*(或|或者).*", r".*(和|及|以及).*",
            r"并.*排除", r"同时"
        ]
        for pattern in parallel_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                scores["parallel"] += 2

        # multi关键词
        multi_patterns = [
            r"统计", r"分析", r"汇总", r"计算",
            r"如果.*则", r"若.*则", r"列出.*并生成", r"生成.*Excel"
        ]
        for pattern in multi_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                scores["multi"] += 2

        # simple关键词（查、找等）
        if re.search(r"^(查|找|搜索|检索)", query):
            scores["simple"] += 1

        max_intent = max(scores, key=scores.get)
        max_score = scores[max_intent]

        return max_intent, max_score

    def _merge_filters(self, entities: Dict[str, Any], include_person: bool = True) -> Dict[str, Any]:
        """合并过滤条件:LLM 给的 filters 为主,正则 entities 兜底补缺。

        只产出 breadth 白名单认得的 key(zrz/rm/wh/cwsj/time_range/exclude),
        其余 key 会被 breadth 静默丢弃,故在此对齐。

        - 对 LLM 偶尔把单值返回成 list(如 rm=["余文杰"])做归一:
          单元素 list 拍平成字符串,多元素保留 list(交给 breadth 做多值 OR)。
        - include_person=False 时不把人名落入 rm 硬过滤(simple 意图用,
          人名已在召回关键词里,再加 AND rm 硬过滤会过度收窄甚至召回归零)。
        """
        def _norm(v):
            """list 归一:去空、单元素拍平为字符串。"""
            if isinstance(v, (list, tuple)):
                vals = [str(x).strip() for x in v if str(x).strip()]
                if not vals:
                    return None
                return vals[0] if len(vals) == 1 else vals
            s = str(v).strip()
            return s or None

        filters: Dict[str, Any] = {}
        # LLM 为主
        llm_filters = (self._llm_struct or {}).get("filters") or {}
        if isinstance(llm_filters, dict):
            for k in ("zrz", "rm", "wh", "time_range", "exclude"):
                raw = llm_filters.get(k)
                if not raw:
                    continue
                if k in ("time_range", "exclude"):
                    filters[k] = raw  # 结构化字段原样保留
                else:
                    nv = _norm(raw)
                    if nv:
                        filters[k] = nv
        # 正则 entities 兜底:仅在 LLM 未给时补
        if "rm" not in filters and entities.get("person_name"):
            filters["rm"] = entities["person_name"]
        if "time_range" not in filters and entities.get("year"):
            yr = entities["year"]
            filters["time_range"] = {"gte": yr, "lte": yr}
        # simple 意图:人名不做硬过滤,避免过度收窄(人名已在召回关键词里)
        if not include_person:
            filters.pop("rm", None)
        return filters

    def _llm_set_op(self) -> str:
        """LLM 给的 set_op(intersect/union)→ 执行层 merge_strategy(intersection/union)。"""
        op = (self._llm_struct or {}).get("set_op")
        return "intersection" if op == "intersect" else "union"

    def _llm_steps(self):
        """取 LLM 给的 steps 列表(≤3),无则返回 None。"""
        steps = (self._llm_struct or {}).get("steps")
        if isinstance(steps, list) and steps:
            return steps[:3]
        return None

    def _generate_execution_plan(
        self,
        intent: str,
        query: str,
        entities: Dict[str, Any],
        keywords: List[str]
    ) -> ExecutionPlan:
        """根据意图类型生成执行计划。"""
        if intent == "simple":
            return self._plan_simple(query, entities, keywords)
        elif intent == "serial":
            return self._plan_serial(query, entities, keywords)
        elif intent == "parallel":
            return self._plan_parallel(query, entities, keywords)
        elif intent == "multi":
            return self._plan_multi(query, entities, keywords)
        else:
            # 默认simple
            return self._plan_simple(query, entities, keywords)

    def _plan_simple(self, query: str, entities: Dict[str, Any], keywords: List[str]) -> ExecutionPlan:
        """生成简单意图的执行计划。"""
        # 过滤条件:LLM 为主 + 正则 entities 兜底,且对齐 breadth 白名单 key
        # simple 意图不把人名落入 rm 硬过滤(人名已在召回关键词里,硬过滤会过度收窄)
        filters = self._merge_filters(entities, include_person=False)

        return ExecutionPlan(
            type="single_shot",
            query=query,
            entities=entities,
            filters=filters,
            retrieval_config={
                "top_k": 5,
                "min_score": 0.7,
                "enable_rerank": True
            }
        )

    def _plan_serial(self, query: str, entities: Dict[str, Any], keywords: List[str]) -> ExecutionPlan:
        """生成串联意图的执行计划。LLM 给 steps 优先,正则降级。"""
        filters = self._merge_filters(entities)
        llm_steps = self._llm_steps()
        if llm_steps:
            steps = []
            for i, s in enumerate(llm_steps, 1):
                if not isinstance(s, dict):
                    continue
                sid = int(s.get("id", i))
                steps.append(ExecutionPlanStep(
                    step_id=sid,
                    action="retrieve" if sid == 1 else "filter_retrieve",
                    query=str(s.get("query", "")).strip() or query,
                    filters=dict(filters),
                    input_from=f"step{sid-1}_results" if sid > 1 else None,
                    output_variable=f"step{sid}_results",
                    top_k=20 if sid == 1 else 10,
                ))
            if steps:
                return ExecutionPlan(type="sequential", steps=steps)
        # 降级:正则分解
        steps = self._decompose_serial_steps(query, entities)
        for st in steps:
            st.filters = dict(filters)
        return ExecutionPlan(type="sequential", steps=steps)

    def _plan_parallel(self, query: str, entities: Dict[str, Any], keywords: List[str]) -> ExecutionPlan:
        """生成并联意图的执行计划。LLM 给 steps/set_op 优先,正则降级。"""
        filters = self._merge_filters(entities)
        merge_strategy = self._llm_set_op()  # intersect→intersection,默认 union

        llm_steps = self._llm_steps()
        if llm_steps:
            branches = []
            for i, s in enumerate(llm_steps, 1):
                if not isinstance(s, dict):
                    continue
                branches.append(ExecutionPlanBranch(
                    branch_id=chr(64 + i),  # A, B, C
                    query=str(s.get("query", "")).strip() or query,
                    filters=dict(filters),
                    top_k=10,
                ))
        else:
            branches = self._decompose_parallel_branches(query, entities)
            for b in branches:
                b.filters = dict(filters)

        # 排除条件:统一收口到 post_filters.exclude(执行层按题名+正文文本匹配)
        post_filters = {}
        exclude = (filters.get("exclude") or [])
        if exclude:
            post_filters["exclude"] = exclude

        return ExecutionPlan(
            type="parallel",
            branches=branches,
            merge_strategy=merge_strategy,
            deduplication=True,
            post_filters=post_filters,
            final_top_k=15
        )

    def _plan_multi(self, query: str, entities: Dict[str, Any], keywords: List[str]) -> ExecutionPlan:
        """生成多步意图的执行计划(真正的工作流状态机)。

        multi 核心能力(对照客户表):
        - 状态机:retrieve → aggregate →(可选)condition_branch,逐状态推进
        - 聚合:按现有字段(责任者/年份/人名/文号)分组计数
        - 动态分支:condition(若分组数/命中数 > 阈值则…)

        识别到聚合/条件语义 → 建 workflow;否则降级为串/并组合(纯多步检索)。
        """
        filters = self._merge_filters(entities)
        struct = self._llm_struct or {}

        # 聚合维度:LLM 给的 group_by 优先,其次按查询关键词推断
        group_by = struct.get("group_by") or self._infer_group_by(query)
        has_aggregate = bool(group_by) or any(w in query for w in ("统计", "汇总", "分组", "各", "多少", "数量", "计数"))

        if not has_aggregate:
            # 无聚合语义 → 退化为串/并组合检索
            llm_steps = self._llm_steps()
            if llm_steps and any(isinstance(s, dict) and s.get("mode") == "parallel" for s in llm_steps):
                return self._plan_parallel(query, entities, keywords)
            return self._plan_serial(query, entities, keywords)

        # 构建工作流状态图:检索 → 聚合 →(有条件则)动态分支 → 循环列清单 → 导出占位
        states: List[ExecutionPlanWorkflowState] = []
        states.append(ExecutionPlanWorkflowState(
            state_id="retrieve",
            action="retrieve",
            query=query,
            filters=dict(filters),
            output_variable="docs",
        ))
        states.append(ExecutionPlanWorkflowState(
            state_id="aggregate",
            action="aggregate_query",
            group_by=group_by or "zrz",
            aggregate_function="count",
            input_from="docs",
            output_variable="stats",
        ))

        condition = self._extract_condition(query, struct)
        wants_list = bool(condition) or any(w in query for w in ("列出", "清单", "明细", "导出", "生成"))

        if condition:
            # 动态分支:条件满足→走"循环列清单"线;不满足→直接结束
            states.append(ExecutionPlanWorkflowState(
                state_id="condition_branch",
                action="condition_branch",
                input_from="stats",
                condition=condition,
                output_variable="matched",
                on_true="loop_list" if wants_list else "end",
                on_false="end",
            ))
            if wants_list:
                # 循环:对每个满足条件的分组逐个列清单
                states.append(ExecutionPlanWorkflowState(
                    state_id="loop_list",
                    action="loop_retrieve",
                    loop_over="__matched_groups__",
                    loop_item_action="retrieve",
                    output_variable="listed",
                ))
                # 终点:产出清单(导出 Excel 占位)
                states.append(ExecutionPlanWorkflowState(
                    state_id="export",
                    action="list_export",
                    input_from="listed",
                    format="xlsx",
                    output_variable="exported",
                ))

        return ExecutionPlan(type="workflow", states=states, state_transitions={})

    def _infer_group_by(self, query: str) -> Optional[str]:
        """从查询推断聚合分组字段(映射到表字段)。无则 None。"""
        mapping = [
            (("责任者", "部门", "单位", "机构"), "zrz"),
            (("年", "年份", "年度"), "cwsj"),
            (("人", "人名", "个人"), "rm"),
            (("文号",), "wh"),
        ]
        for words, field in mapping:
            if any(w in query for w in words):
                return field
        return None

    def _extract_condition(self, query: str, struct: Dict[str, Any]) -> str:
        """提取动态分支条件。LLM 给的 condition 优先,否则规则解析"若…大于N"。"""
        cond = struct.get("condition")
        if cond:
            return str(cond)
        if "若" in query or "如果" in query or "大于" in query or "超过" in query:
            m = re.search(r"(?:大于|超过|>)\s*(\d+)", query)
            threshold = m.group(1) if m else "10"
            return f"count > {threshold}"
        return ""

    def _decompose_serial_steps(self, query: str, entities: Dict[str, Any]) -> List[ExecutionPlanStep]:
        """分解串联步骤。"""
        steps = []

        # 简单规则分解：识别"先...再...然后..."模式
        if "先" in query and "再" in query:
            parts = re.split(r'[，,]?(?:先|再|然后|接着|最后)', query)
            parts = [p.strip() for p in parts if p.strip()]

            for i, part in enumerate(parts[:3], 1):  # 最多3步
                step = ExecutionPlanStep(
                    step_id=i,
                    action="retrieve" if i == 1 else "filter_retrieve",
                    query=part,
                    filters={},
                    input_from=f"step{i-1}_results" if i > 1 else None,
                    output_variable=f"step{i}_results",
                    top_k=20 if i == 1 else 10
                )
                steps.append(step)
        else:
            # 默认单步
            steps.append(ExecutionPlanStep(
                step_id=1,
                action="retrieve",
                query=query,
                filters={},
                output_variable="step1_results",
                top_k=10
            ))

        return steps

    def _decompose_parallel_branches(self, query: str, entities: Dict[str, Any]) -> List[ExecutionPlanBranch]:
        """分解并联分支。"""
        branches = []

        # 识别"或"关系
        if "或" in query or "或者" in query:
            parts = re.split(r'或者?', query)
            for i, part in enumerate(parts[:3], 1):  # 最多3个分支
                branch = ExecutionPlanBranch(
                    branch_id=chr(64 + i),  # A, B, C
                    query=part.strip(),
                    filters={},
                    top_k=10
                )
                branches.append(branch)
        else:
            # 默认单分支
            branches.append(ExecutionPlanBranch(
                branch_id="A",
                query=query,
                filters={},
                top_k=10
            ))

        return branches

    def _decompose_workflow_states(self, query: str, entities: Dict[str, Any]) -> List[ExecutionPlanWorkflowState]:
        """分解工作流状态。"""
        states = []

        # 简单实现：识别"统计...若...则..."模式
        if "统计" in query:
            # 聚合状态
            states.append(ExecutionPlanWorkflowState(
                state_id="aggregate",
                action="aggregate_query",
                query=query,
                output_variable="stats"
            ))

            # 条件检查状态
            if "若" in query or "如果" in query:
                states.append(ExecutionPlanWorkflowState(
                    state_id="condition_check",
                    action="filter_by_condition",
                    input_from="stats",
                    condition="count > 50",
                    output_variable="filtered"
                ))

        return states

    def _get_doc_type_synonyms(self, doc_type: str) -> List[str]:
        """获取文档类型的同义词。"""
        synonym_map = {
            "合同": ["合同", "协议", "契约"],
            "任免": ["任免", "任命", "免职", "人事调动", "职务变动"],
            "会议纪要": ["会议纪要", "会议记录", "纪要"],
            "通知": ["通知", "通告", "公告"],
        }
        return synonym_map.get(doc_type, [doc_type])
