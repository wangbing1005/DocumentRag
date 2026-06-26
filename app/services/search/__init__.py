"""检索服务包:意图识别、广度检索、深度检索、查询扩展、编排。"""

# Phase 1: 统一漂移引擎
from .broad_recall import BroadRecallService, broad_recall
from .rerank_group import RerankGroupService, rerank_and_group
from .depth_exhaust import DepthExhaustService, depth_exhaust
from .drift_orchestrator import DriftOrchestratorService, information_drift
from .unified_engine import UnifiedSearchEngine, search_with_drift

# Phase 2: 意图编排层
from .intent_orchestrator import IntentOrchestrator, orchestrate_search

__all__ = [
    # Phase 1: 统一漂移引擎
    "BroadRecallService",
    "broad_recall",
    "RerankGroupService",
    "rerank_and_group",
    "DepthExhaustService",
    "depth_exhaust",
    "DriftOrchestratorService",
    "information_drift",
    "UnifiedSearchEngine",
    "search_with_drift",

    # Phase 2: 意图编排层
    "IntentOrchestrator",
    "orchestrate_search",
]

