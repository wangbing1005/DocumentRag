"""核心领域数据结构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ArchiveDocument:
    """档案文档(检索/上层统一使用的四个核心字段)。"""

    doc_id: str   # 档号(wjjdh)
    title: str    # 题名(ztm)
    content: str  # 正文内容
    date: str     # 成文时间(cwsj)
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外元数据
    score: float = 0.0  # 相关性得分


@dataclass
class RetrievalResult:
    """单条检索结果:文档 + 各路打分(供重排/调试)。"""

    document: ArchiveDocument
    fulltext_score: float = 0.0   # 全文相关性得分(越大越相关)
    vector_distance: float = 0.0  # 向量距离(越小越相关)
    keyword_hit: bool = False     # 是否命中关键词路
    final_score: float = 0.0      # 重排后的融合得分


@dataclass
class QAAnswer:
    """问答结果。"""

    answer: str
    sources: List[ArchiveDocument] = field(default_factory=list)


@dataclass
class IngestStats:
    """导入统计。"""

    imported: int = 0
    skipped: int = 0
    errors: int = 0

    def as_dict(self) -> dict:
        return {"imported": self.imported, "skipped": self.skipped, "errors": self.errors}


# ============ Agent处理流程数据结构 ============

@dataclass
class QueryPreprocessResult:
    """Query Preprocess Agent输出结果。"""

    processed_query: str                           # 清洗后的查询
    keywords: List[str] = field(default_factory=list)  # 关键词列表
    vectors: List[List[float]] = field(default_factory=list)  # 查询向量
    entities: Dict[str, Any] = field(default_factory=dict)  # 实体信息
    preprocessing_trace: Dict[str, Any] = field(default_factory=dict)  # 预处理过程追踪


@dataclass
class ExecutionPlanStep:
    """执行计划中的单个步骤。"""

    step_id: int
    action: str  # retrieve | filter_retrieve | aggregate_query | filter_by_condition | export_data | extract_attachments
    query: str
    filters: Dict[str, Any] = field(default_factory=dict)
    input_from: Optional[str] = None  # 输入变量名（依赖前序结果）
    output_variable: Optional[str] = None  # 输出变量名
    top_k: int = 10
    condition: str = ""  # 条件表达式（用于workflow）


@dataclass
class ExecutionPlanBranch:
    """并联意图的分支。"""

    branch_id: str
    query: str
    filters: Dict[str, Any] = field(default_factory=dict)
    top_k: int = 10


@dataclass
class ExecutionPlanWorkflowState:
    """工作流状态。"""

    state_id: str
    action: str
    query: str = ""
    time_range: Optional[Dict[str, str]] = None
    group_by: Optional[str] = None
    aggregate_function: Optional[str] = None
    input_from: Optional[str] = None
    output_variable: Optional[str] = None
    condition: str = ""
    filters: Dict[str, Any] = field(default_factory=dict)
    format: str = ""
    filename: str = ""
    # 动态分支:condition 为真/假时跳转到的 state_id(None=顺序推进/结束)
    on_true: Optional[str] = None
    on_false: Optional[str] = None
    # 循环:对 loop_over 变量(如分组结果)的每个对象执行 loop_item_action
    loop_over: Optional[str] = None
    loop_item_action: Optional[str] = None


@dataclass
class ExecutionPlan:
    """Intent Router Agent生成的执行计划。"""

    type: str  # single_shot | sequential | parallel | workflow

    # single_shot 参数
    query: str = ""
    entities: Dict[str, Any] = field(default_factory=dict)
    retrieval_config: Dict[str, Any] = field(default_factory=dict)
    filters: Dict[str, Any] = field(default_factory=dict)

    # sequential 参数
    steps: List[ExecutionPlanStep] = field(default_factory=list)

    # parallel 参数
    branches: List[ExecutionPlanBranch] = field(default_factory=list)
    merge_strategy: str = "union"  # union | intersection
    deduplication: bool = True
    post_filters: Dict[str, Any] = field(default_factory=dict)
    final_top_k: int = 10

    # workflow 参数
    states: List[ExecutionPlanWorkflowState] = field(default_factory=list)
    state_transitions: Dict[str, str] = field(default_factory=dict)


@dataclass
class IntentRouterResult:
    """Intent Router Agent输出结果。"""

    intent: str  # simple | serial | parallel | multi
    confidence: float
    execution_plan: ExecutionPlan
    decomposition_trace: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridRetrievalResult:
    """Hybrid Retrieval Agent输出结果（重命名避免与旧RetrievalResult冲突）。"""

    documents: List[ArchiveDocument]
    strategy: str  # single_shot | sequential | parallel | workflow
    retrieval_metadata: Dict[str, Any] = field(default_factory=dict)
    step_results: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ContextBuilderResult:
    """Context Builder Agent输出结果。"""

    context: str
    quality_score: float
    is_sufficient: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnswerGenerationResult:
    """Answer Generation Agent输出结果。"""

    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    generation_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FinalResult:
    """Result Agent最终输出结果。"""

    status: str
    query: str
    answer: str
    sources: List[ArchiveDocument]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowTask:
    """多步意图异步长任务的状态记录。

    multi 意图流程长(多轮检索+聚合+逐对象循环),转后台异步执行,
    前端凭 task_id 轮询进度/结果。
    """

    task_id: str
    query: str
    status: str = "pending"   # pending | running | completed | failed
    progress: Dict[str, Any] = field(default_factory=dict)  # {current_state, total, ...}
    result: Optional[FinalResult] = None
    error: Optional[str] = None
    created_at: float = 0.0
    updated_at: float = 0.0


# ============ 旧的数据结构（向后兼容） ============

@dataclass
class SearchStep:
    """执行计划中的单步。"""

    id: int
    query: str
    mode: str = "serial"            # serial(依赖前序) | parallel(并行分支)
    depends_on: Optional[int] = None  # 依赖的步骤 id(serial 用)
    condition: str = ""             # 动态分支条件(multi 用,本期可空)
    exclude: List[str] = field(default_factory=list)  # 排除条件


@dataclass
class SearchPlan:
    """意图识别输出的执行计划。"""

    intent: str = "simple"          # simple | serial | parallel | multi
    keywords: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    rewrites: List[str] = field(default_factory=list)
    filters: Dict = field(default_factory=dict)   # {zrz, rm, time_range, exclude}
    steps: List[SearchStep] = field(default_factory=list)
    set_op: str = "union"           # parallel 分支合并算子:union(或) | intersect(和)


@dataclass
class Clue:
    """深度检索抽取的线索。"""

    type: str                       # person | org | event | pending
    value: str


@dataclass
class SearchBatch:
    """流式检索的一批结果(检索一轮返回一批)。"""

    step: int                       # 第几轮/步
    documents: List[ArchiveDocument] = field(default_factory=list)
    clues: List[Clue] = field(default_factory=list)
    finished: bool = False          # 是否已是最后一批
    reason: str = ""                # 停止原因(收敛/到上限/无新线索/失败)


@dataclass
class SearchResult:
    """检索最终结果(非流式)。"""

    intent: str
    documents: List[ArchiveDocument] = field(default_factory=list)
    trace: List[Dict] = field(default_factory=list)  # 深度检索线索链,可溯源


# ============ 广度/深度/漂移数据结构 ============

@dataclass
class Dimension:
    """主题维度（广度拆分的一个信息维度）。

    例如："查小李的信息" → 个人基本信息、就业履历、家庭关系等维度
    """
    dimension_id: str          # 维度标识，如 "dim_1"
    dimension_name: str        # 维度名称，如 "就业履历"
    description: str           # 维度定义描述，供深度挖掘时判断边界
    is_target: bool            # 是否用户目标维度（明确问题过滤用）
    seed_docs: List[ArchiveDocument] = field(default_factory=list)  # 召回+分组得到的种子档案


@dataclass
class Citation:
    """溯源引用：总结中的一个信息点对应哪条档案的哪段原文。

    用于信息漂移返回时的溯源，前端可点击跳转到原文。
    """
    claim: str        # 总结中的信息点（如："小李于2015年入职A公司"）
    doc_id: str       # 来源档案ID（档号）
    doc_title: str    # 来源档案题名
    evidence: str     # 档案原文片段，支持该信息点的证据（不改写，原文引用）
    start_pos: int = -1  # 原文片段在正文中的起始位置（可选，用于高亮；-1表示未计算）


@dataclass
class DriftBatch:
    """信息漂移的单批返回结构。

    每完成一个维度的深度穷尽，返回一个 DriftBatch（流式）。

    返回格式为"问题-答案-溯源":
    - question: 该维度提炼的核心问题(疑问句)
    - answer: 针对问题的精炼回答(只包含与查询主体直接相关的信息)
    - sources: 溯源引用(answer中每个信息点的原文证据)
    """
    batch_id: int               # 第几批（对应第几个目标维度）
    dimension_name: str         # 维度名称
    documents: List[ArchiveDocument]   # 该维度增量去重后的档案
    document_count: int         # 档案数量
    question: str               # 该维度的核心问题
    answer: str                 # 针对问题的精炼回答
    sources: List[Citation]     # 溯源引用列表(answer中的信息点 → 原文证据)
    is_final: bool              # 是否最后一批
    metadata: Dict[str, Any] = field(default_factory=dict)  # 额外元数据
    # 向后兼容旧字段(可选)
    summary: str = ""           # 已废弃,用 question+answer 代替
    citations: List[Citation] = field(default_factory=list)  # 已废弃,用 sources 代替


