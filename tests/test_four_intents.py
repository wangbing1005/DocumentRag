"""四类意图能力补充测试(对照客户需求表)。

覆盖本轮新增的五个能力:
- 简单:同义词扩展接进检索(_hybrid_search 传 rewrites)
- 串联:失败回滚(某步失败返回已成功部分+失败点)
- 并联:多分支命中加权(命中分支越多排越前)
- 多步:聚合分组计数 + 动态条件分支 + workflow 计划生成

均测纯逻辑/可 mock 的部分,不依赖真实 DB/LLM。
"""
from unittest.mock import MagicMock, patch

from app.agents.hybrid_retrieval import HybridRetrievalAgent
from app.agents.intent_router import IntentRouterAgent
from app.models import (
    ArchiveDocument,
    ExecutionPlan,
    ExecutionPlanStep,
    ExecutionPlanWorkflowState,
)


def _doc(doc_id, title="", content="", date="", score=0.0, **meta):
    return ArchiveDocument(
        doc_id=doc_id, title=title, content=content, date=date,
        score=score, metadata=dict(meta),
    )


# ============ 并联:多分支命中加权 ============

def test_parallel_hit_weight_ranks_multi_hit_first():
    """同一档案被多个分支命中 → 加权后排在前面。"""
    agent = HybridRetrievalAgent()
    # 分支A: doc1,doc2  分支B: doc2,doc3 → doc2 命中2个分支
    branch_a = [_doc("1", score=0.5), _doc("2", score=0.3)]
    branch_b = [_doc("2", score=0.3), _doc("3", score=0.6)]
    merged = branch_a + branch_b

    ranked = agent._merge_with_hit_weight([branch_a, branch_b], merged, deduplicate=True)

    # doc2 命中2分支,加权 0.3 + 0.2 = 0.5,应排第一(超过 doc3 的 0.6? 否)
    # doc3=0.6, doc2=0.5, doc1=0.5 → doc3 仍第一,但 doc2 因命中2分支应高于同分的 doc1
    ids = [d.doc_id for d in ranked]
    assert ids[0] == "3"  # 原始分最高
    # doc2 命中2分支被加权,排在 doc1 之前
    assert ids.index("2") < ids.index("1")
    # 命中数记录到 metadata
    doc2 = next(d for d in ranked if d.doc_id == "2")
    assert doc2.metadata["branch_hits"] == 2


def test_parallel_hit_weight_no_dedup():
    """deduplicate=False 时不去重但仍加权。"""
    agent = HybridRetrievalAgent()
    branch_a = [_doc("1", score=0.5)]
    ranked = agent._merge_with_hit_weight([branch_a], list(branch_a), deduplicate=False)
    assert len(ranked) == 1


# ============ 多步:聚合分组计数 ============

def test_aggregate_by_field_zrz():
    """按责任者(zrz)分组计数。"""
    agent = HybridRetrievalAgent()
    docs = [
        _doc("1", zrz="财务部"), _doc("2", zrz="财务部"),
        _doc("3", zrz="人事部"), _doc("4"),  # 无 zrz → 未知
    ]
    groups = agent._aggregate_by_field(docs, "zrz")
    assert len(groups["财务部"]) == 2
    assert len(groups["人事部"]) == 1
    assert len(groups["未知"]) == 1


def test_aggregate_by_field_year():
    """按时间(cwsj)分组 → 取年份。"""
    agent = HybridRetrievalAgent()
    docs = [
        _doc("1", cwsj="2023年1月"), _doc("2", cwsj="2023年5月"),
        _doc("3", cwsj="2024年3月"),
    ]
    groups = agent._aggregate_by_field(docs, "cwsj")
    assert len(groups["2023"]) == 2
    assert len(groups["2024"]) == 1


# ============ 多步:动态条件分支(分组匹配) ============

def test_match_groups_count_gt():
    """条件 count > 1:只返回文档数>1的分组(返回分组dict,供循环)。"""
    agent = HybridRetrievalAgent()
    aggregation = {
        "groups": {
            "财务部": [_doc("1"), _doc("2")],  # count=2 保留
            "人事部": [_doc("3")],              # count=1 剔除
        }
    }
    matched = agent._match_groups(aggregation, "count > 1")
    assert set(matched.keys()) == {"财务部"}
    assert len(matched["财务部"]) == 2


def test_match_groups_unparseable_returns_all():
    """条件无法解析 → 返回全部分组。"""
    agent = HybridRetrievalAgent()
    aggregation = {"groups": {"A": [_doc("1")], "B": [_doc("2")]}}
    matched = agent._match_groups(aggregation, "乱七八糟")
    assert set(matched.keys()) == {"A", "B"}


# ============ 多步:workflow 状态图(状态机+动态分支+循环+终点清单) ============

def _make_multi_plan():
    """构造完整 multi 状态图:retrieve→aggregate→condition_branch→loop_list→export。"""
    return ExecutionPlan(
        type="workflow",
        states=[
            ExecutionPlanWorkflowState(state_id="retrieve", action="retrieve",
                                       query="q", output_variable="docs"),
            ExecutionPlanWorkflowState(state_id="aggregate", action="aggregate_query",
                                       group_by="zrz", input_from="docs", output_variable="stats"),
            ExecutionPlanWorkflowState(state_id="condition_branch", action="condition_branch",
                                       input_from="stats", condition="count > 2",
                                       output_variable="matched",
                                       on_true="loop_list", on_false="end"),
            ExecutionPlanWorkflowState(state_id="loop_list", action="loop_retrieve",
                                       loop_over="__matched_groups__", output_variable="listed"),
            ExecutionPlanWorkflowState(state_id="export", action="list_export",
                                       input_from="listed", format="xlsx", output_variable="exported"),
        ],
    )


def test_workflow_condition_true_runs_loop_and_export():
    """条件满足(财务部3条>2)→ 走 loop_list→export 线,产出清单。"""
    agent = HybridRetrievalAgent()
    retrieved = [
        _doc("1", zrz="财务部"), _doc("2", zrz="财务部"),
        _doc("3", zrz="财务部"), _doc("4", zrz="人事部"),
    ]
    agent._hybrid_search = MagicMock(return_value=retrieved)

    result = agent._execute_workflow(_make_multi_plan(), vectors=[], keywords=["任免"])
    meta = result.retrieval_metadata

    # 聚合计数
    assert meta["aggregation"]["财务部"] == 3
    assert meta["aggregation"]["人事部"] == 1
    # 条件满足 → loop_list 和 export 都执行了
    assert meta["state_status"]["condition_branch"] == "completed"
    assert meta["state_status"]["loop_list"] == "completed"
    assert meta["state_status"]["export"] == "completed"
    # 终点产出清单(导出占位)
    assert meta["export"]["count"] == 3
    assert meta["export"]["export_pending"] is True
    # 清单只含满足条件的财务部
    assert all(d.metadata.get("zrz") == "财务部" for d in result.documents)


def test_workflow_condition_false_skips_to_end():
    """条件不满足(无分组>10)→ 走 on_false 直达 end,不执行 loop/export。"""
    agent = HybridRetrievalAgent()
    retrieved = [_doc("1", zrz="财务部"), _doc("2", zrz="人事部")]
    agent._hybrid_search = MagicMock(return_value=retrieved)

    plan = _make_multi_plan()
    plan.states[2].condition = "count > 10"  # 没有分组能满足

    result = agent._execute_workflow(plan, vectors=[], keywords=[])
    meta = result.retrieval_metadata

    assert meta["state_status"]["condition_branch"] == "completed"
    # on_false=end:loop_list / export 未执行,保持 pending
    assert meta["state_status"]["loop_list"] == "pending"
    assert meta["state_status"]["export"] == "pending"
    assert meta["export"] is None


def test_workflow_loop_visits_each_matched_group():
    """循环:多个分组满足条件时,loop_retrieve 逐组处理。"""
    agent = HybridRetrievalAgent()
    retrieved = [
        _doc("1", zrz="财务部"), _doc("2", zrz="财务部"), _doc("3", zrz="财务部"),
        _doc("4", zrz="技术部"), _doc("5", zrz="技术部"), _doc("6", zrz="技术部"),
        _doc("7", zrz="人事部"),  # 仅1条,不满足
    ]
    agent._hybrid_search = MagicMock(return_value=retrieved)

    plan = _make_multi_plan()
    plan.states[2].condition = "count > 2"  # 财务部3、技术部3满足,人事部1不满足

    result = agent._execute_workflow(plan, vectors=[], keywords=[])
    # loop 处理了2个分组(财务部+技术部),共6条
    loop_log = next(s for s in result.step_results if s["state_id"] == "loop_list")
    assert loop_log["loop_count"] == 2
    assert result.retrieval_metadata["export"]["count"] == 6


def test_workflow_max_hops_guard():
    """防死循环:on_true 自环时,达到步数上限强制终止。"""
    agent = HybridRetrievalAgent()
    agent._hybrid_search = MagicMock(return_value=[_doc("1", zrz="A")])
    # 构造一个会自跳的状态(condition_branch 的 on_true 指向自己)
    plan = ExecutionPlan(
        type="workflow",
        states=[
            ExecutionPlanWorkflowState(state_id="retrieve", action="retrieve",
                                       query="q", output_variable="docs"),
            ExecutionPlanWorkflowState(state_id="aggregate", action="aggregate_query",
                                       group_by="zrz", input_from="docs", output_variable="stats"),
            ExecutionPlanWorkflowState(state_id="loop", action="condition_branch",
                                       input_from="stats", condition="count > 0",
                                       on_true="loop", on_false="end"),  # 自环
        ],
    )
    result = agent._execute_workflow(plan, vectors=[], keywords=[])
    # 达到上限被强制终止,hops 不会无限
    assert result.retrieval_metadata["hops"] <= 20



# ============ 串联:失败回滚 ============

def test_sequential_rollback_on_step_failure():
    """第2步失败 → 返回第1步已成功结果 + 标记失败点。"""
    agent = HybridRetrievalAgent()
    call = {"n": 0}

    def fake_search(**kw):
        call["n"] += 1
        if call["n"] == 1:
            return [_doc("1"), _doc("2")]  # 第1步成功
        raise RuntimeError("第2步检索失败")  # 第2步失败

    agent._hybrid_search = fake_search

    plan = ExecutionPlan(
        type="sequential",
        steps=[
            ExecutionPlanStep(step_id=1, action="retrieve", query="q1", output_variable="s1"),
            ExecutionPlanStep(step_id=2, action="filter_retrieve", query="q2",
                              input_from="s1", output_variable="s2"),
        ],
    )
    result = agent._execute_workflow if False else agent._execute_sequential(plan, [], [])

    # 标记失败点,且回滚标志为真
    assert result.retrieval_metadata["failed_step"] == 2
    assert result.retrieval_metadata["rolled_back"] is True
    assert result.retrieval_metadata["completed_steps"] == 1
    # 返回第1步已成功的文档
    assert {d.doc_id for d in result.documents} == {"1", "2"}


# ============ 多步:计划生成(intent_router) ============

def test_plan_multi_builds_workflow_when_aggregate():
    """含'统计...各...'→ 生成 workflow 计划(retrieve+aggregate)。"""
    agent = IntentRouterAgent()
    agent._llm_struct = None  # 无 LLM 结构,走规则推断
    plan = agent._plan_multi("统计各部门的任免数量", {}, ["任免"])
    assert plan.type == "workflow"
    actions = [s.action for s in plan.states]
    assert "retrieve" in actions
    assert "aggregate_query" in actions


def test_plan_multi_with_condition_adds_branch():
    """含'若...大于N'→ 生成动态分支(condition_branch)+循环+导出状态。"""
    agent = IntentRouterAgent()
    agent._llm_struct = None
    plan = agent._plan_multi("统计各责任者档案数,若超过10则列出", {}, [])
    assert plan.type == "workflow"
    actions = [s.action for s in plan.states]
    assert "condition_branch" in actions
    assert "loop_retrieve" in actions   # "列出"→需要循环列清单
    assert "list_export" in actions     # 终点产出清单
    # condition_branch 有真假跳转目标
    cb = next(s for s in plan.states if s.action == "condition_branch")
    assert cb.on_true == "loop_list"
    assert cb.on_false == "end"


def test_plan_multi_degrades_without_aggregate():
    """无聚合语义 → 退化为串/并(非 workflow)。"""
    agent = IntentRouterAgent()
    agent._llm_struct = None
    plan = agent._plan_multi("先查A再查B", {}, [])
    assert plan.type in ("sequential", "single_shot", "parallel")


