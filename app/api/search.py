"""检索路由:POST /api/search/drift,广度/深度/信息漂移一体的 SSE 流式检索。

流程:预处理 → 意图识别 → 意图编排 → 统一引擎(广度三路召回 + 维度聚类 + 逐维度深度穷尽)
按维度一轮轮 yield DriftBatch(供前端逐批展示)。
"""
from __future__ import annotations

import json
import logging
import time

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

import uuid

from ..lib.logging import bind_trace_id
from ..schemas.search import SearchRequest
from .deps import require_auth

router = APIRouter()
logger = logging.getLogger("documentrag.api.search")


@router.post("/search/drift", dependencies=[Depends(require_auth)])
def search_with_drift_api(req: SearchRequest):
    """广度/深度/信息漂移检索系统（Phase 1 + Phase 2）。

    新检索系统特性：
    - 广度拓展：自动发现多个主题维度
    - 深度穷尽：在每个维度内挖掘所有相关档案
    - 信息漂移：按维度分批返回（总结+溯源）
    - 意图编排：支持 simple/serial/parallel/multi 四种意图

    流式返回格式（SSE）：
    每个维度返回一个 DriftBatch：
    {
        "batch_id": 1,
        "dimension_name": "就业履历",
        "document_count": 47,
        "summary": "整合后的总结...",
        "citations": [
            {
                "claim": "信息点",
                "doc_id": "档案ID",
                "doc_title": "档案题名",
                "evidence": "原文证据"
            }
        ],
        "documents": [档案列表],
        "is_final": false
    }
    """
    from ..agents.query_preprocess import QueryPreprocessAgent
    from ..agents import IntentRouterAgent
    from ..services.search.intent_orchestrator import IntentOrchestrator

    trace_id = uuid.uuid4().hex[:8]

    def generate_drift_stream():
        t0 = time.time()
        logger.info("========== /search/drift 开始 ========== query=%r", req.query)
        try:
            # 首事件回传 trace_id,便于前端/排查关联
            yield f"data: {json.dumps({'type': 'trace', 'trace_id': trace_id}, ensure_ascii=False)}\n\n"

            # Step 1: 预处理
            preprocessor = QueryPreprocessAgent()
            preprocess_result = preprocessor.process(req.query)
            logger.info(
                "【预处理】processed_query=%r entities=%s keywords=%s vectors=%d维",
                preprocess_result.processed_query, preprocess_result.entities,
                preprocess_result.keywords, len(preprocess_result.vectors),
            )

            # 发送预处理结果
            yield f"data: {json.dumps({'type': 'preprocess', 'processed_query': preprocess_result.processed_query, 'entities': preprocess_result.entities}, ensure_ascii=False)}\n\n"

            # Step 2: 意图识别
            intent_router = IntentRouterAgent()
            intent_result = intent_router.route(preprocess_result)
            logger.info(
                "【意图】intent=%s confidence=%.2f (耗时 %.1fs)",
                intent_result.intent, intent_result.confidence, time.time() - t0,
            )

            # 发送意图识别结果
            yield f"data: {json.dumps({'type': 'intent', 'intent': intent_result.intent, 'confidence': intent_result.confidence}, ensure_ascii=False)}\n\n"

            # Step 3: 意图编排 + 信息漂移（流式返回）
            orchestrator = IntentOrchestrator()

            batch_count = 0
            for batch in orchestrator.orchestrate(preprocess_result, intent_result):
                batch_count += 1
                logger.info(
                    "【漂移batch#%d】维度=%s 档案=%d sources=%d is_final=%s (累计耗时 %.1fs)",
                    batch_count, batch.dimension_name, batch.document_count,
                    len(batch.sources), batch.is_final, time.time() - t0,
                )
                # 构造返回数据
                batch_data = {
                    "type": "drift_batch",
                    "batch_id": batch.batch_id,
                    "dimension_name": batch.dimension_name,
                    "document_count": batch.document_count,
                    "question": batch.question,
                    "answer": batch.answer,
                    "sources": [
                        {
                            "claim": s.claim,
                            "doc_id": s.doc_id,
                            "doc_title": s.doc_title,
                            "evidence": s.evidence,
                        }
                        for s in batch.sources
                    ],
                    "documents": [
                        {
                            "doc_id": d.doc_id,
                            "title": d.title,
                            "content": d.content[:300],  # 截取前300字
                            "date": d.date,
                            "score": d.score,
                            "metadata": d.metadata,
                        }
                        for d in batch.documents[:20]  # 最多返回前20条
                    ],
                    "is_final": batch.is_final,
                    "metadata": batch.metadata,
                }

                yield f"data: {json.dumps(batch_data, ensure_ascii=False)}\n\n"

            logger.info(
                "========== /search/drift 完成 ========== 共 %d 个维度batch 总耗时 %.1fs",
                batch_count, time.time() - t0,
            )
            # 完成标记
            yield "data: [DONE]\n\n"

        except Exception as e:
            import traceback
            logger.error("/search/drift 异常: %s\n%s", e, traceback.format_exc())
            error_data = {
                "type": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        bind_trace_id(generate_drift_stream(), trace_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 nginx 缓冲
        }
    )
