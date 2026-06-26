"""统一检索引擎：广度/深度/信息漂移完整流程。

这是 Phase 1 的统一入口，整合了：
1. broad_recall - 混合召回
2. rerank_group - 重排+分组+目标判定
3. depth_exhaust - 深度穷尽
4. drift_orchestrator - 信息漂移编排

使用方式：
```python
from app.services.search.unified_engine import search_with_drift

# 流式返回 DriftBatch
for batch in search_with_drift(query="查小李的信息", intent="simple"):
    print(f"维度{batch.batch_id}: {batch.dimension_name}")
    print(f"档案数: {batch.document_count}")
    print(f"总结: {batch.summary}")
    print(f"溯源: {len(batch.citations)}条")
```

输出：
- Generator[DriftBatch]
- 明确问题 → 1个batch
- 笼统问题 → N个batch
"""
from __future__ import annotations

import logging
from typing import Dict, Generator, List, Optional

from ...config import AppConfig, get_config
from ...models import DriftBatch, SearchPlan
from .broad_recall import BroadRecallService
from .rerank_group import RerankGroupService
from .drift_orchestrator import DriftOrchestratorService

logger = logging.getLogger("documentrag.services.search.unified_engine")


class UnifiedSearchEngine:
    """统一检索引擎：广度/深度/信息漂移。"""

    def __init__(self, config: Optional[AppConfig] = None):
        """初始化。

        Args:
            config: 应用配置
        """
        self.config = config or get_config()
        self.recall_service = BroadRecallService(config)
        self.rerank_group_service = RerankGroupService(config)
        self.drift_service = DriftOrchestratorService(config)

    def search(
        self,
        query: str,
        intent: str,
        plan: Optional[SearchPlan] = None,
        filters: Optional[Dict] = None,
    ) -> Generator[DriftBatch, None, None]:
        """统一检索引擎：完整流程。

        Args:
            query: 用户查询
            intent: 意图类型（simple/serial/parallel/multi）
            plan: 检索计划（可选，包含 keywords/rewrites/filters）
            filters: 过滤条件（可选）

        Yields:
            DriftBatch（流式返回，每个维度一个batch）

        流程：
        1. 阶段2：召回（混合检索，大batch）
        2. 阶段3：重排+分组+目标判定
        3. 阶段4+5：遍历目标维度，深度穷尽+信息漂移
        """
        logger.info(f"========== 统一检索引擎启动 ==========")
        logger.info(f"query: {query}")
        logger.info(f"intent: {intent}")

        # 阶段2：召回
        logger.info("【阶段2】召回")
        recalled_docs = self.recall_service.recall(
            query=query,
            intent=intent,
            plan=plan,
            filters=filters,
        )

        if not recalled_docs:
            logger.warning("召回为空,返回'未找到'batch")
            # 构造一个"未找到"batch,告知前端数据库里没有相关档案
            from ...models import DriftBatch, Citation
            yield DriftBatch(
                batch_id=1,
                dimension_name="查询结果",
                documents=[],
                document_count=0,
                question=f"数据库中是否有关于'{query}'的档案记录?",
                answer=f"抱歉,档案库中未找到相关记录。请确认查询关键词是否准确,或尝试使用其他关键词重新检索。",
                sources=[],
                is_final=True,
                metadata={"reason": "recall_empty"},
                summary="未找到相关档案",
                citations=[],
            )
            return

        logger.info(f"召回完成: {len(recalled_docs)} 条档案")

        # 阶段3：重排+分组+目标判定
        logger.info("【阶段3】重排+分组+目标判定")
        target_dimensions = self.rerank_group_service.rerank_and_group(
            query=query,
            docs=recalled_docs,
        )

        if not target_dimensions:
            logger.warning("未发现目标维度，结束检索")
            return

        logger.info(f"发现 {len(target_dimensions)} 个目标维度")
        for dim in target_dimensions:
            logger.info(f"  - {dim.dimension_name}: {len(dim.seed_docs)} 条种子档案")

        # 阶段4+5：深度穷尽+信息漂移
        logger.info("【阶段4+5】深度穷尽+信息漂移")
        for batch in self.drift_service.drift(
            dimensions=target_dimensions,
            original_query=query,
        ):
            logger.info(
                f"漂移返回: batch_{batch.batch_id} - {batch.dimension_name} "
                f"({batch.document_count}条档案)"
            )
            yield batch

        logger.info(f"========== 统一检索引擎完成 ==========")


def search_with_drift(
    query: str,
    intent: str = "simple",
    plan: Optional[SearchPlan] = None,
    filters: Optional[Dict] = None,
    config: Optional[AppConfig] = None,
) -> Generator[DriftBatch, None, None]:
    """统一检索引擎（函数式接口）。

    Args:
        query: 用户查询
        intent: 意图类型，默认 simple
        plan: 检索计划，可选
        filters: 过滤条件，可选
        config: 应用配置，可选

    Yields:
        DriftBatch

    示例：
    ```python
    for batch in search_with_drift("查小李的信息"):
        print(batch.dimension_name, batch.document_count)
    ```
    """
    engine = UnifiedSearchEngine(config)
    yield from engine.search(query, intent, plan, filters)
