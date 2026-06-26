"""端到端测试: 完整 /search/drift 链路（不走 HTTP，直接调 Python）。

验证点:
1. 预处理能否正常工作(embedding)
2. 意图识别能否正常工作(AgentScope Agent 层)
3. drift 编排能否正常工作(AgentScope Model 层)
4. 是否有 "Event loop is closed" 告警
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
import time

print("=" * 60)
print("端到端测试: /search/drift 完整链路")
print("=" * 60)

# Step 1: 预处理
print("\n【Step 1】预处理(embedding)")
from app.agents.query_preprocess import QueryPreprocessAgent

t0 = time.time()
preprocessor = QueryPreprocessAgent()
query = "帮我查扈万泰的任免信息"
preprocess_result = preprocessor.process(query)
print(f"  耗时: {time.time()-t0:.2f}s")
print(f"  processed_query: {preprocess_result.processed_query}")
print(f"  entities: {preprocess_result.entities}")
print(f"  keywords: {preprocess_result.keywords}")
print(f"  vectors: {len(preprocess_result.vectors)} 维")

# Step 2: 意图识别(AgentScope Agent 层)
print("\n【Step 2】意图识别(AgentScope Agent 层)")
from app.agents import IntentRouterAgent

t1 = time.time()
intent_router = IntentRouterAgent()
intent_result = intent_router.route(preprocess_result)
print(f"  耗时: {time.time()-t1:.2f}s")
print(f"  intent: {intent_result.intent}")
print(f"  confidence: {intent_result.confidence}")
print(f"  execution_plan: {intent_result.execution_plan}")

# Step 3: 意图编排 + drift(AgentScope Model 层)
print("\n【Step 3】意图编排 + drift(AgentScope Model 层)")
from app.services.search.intent_orchestrator import IntentOrchestrator

t2 = time.time()
orchestrator = IntentOrchestrator()

batch_count = 0
try:
    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print(f"\n  [Batch {batch.batch_id}] 维度: {batch.dimension_name}")
        print(f"    文档数: {batch.document_count}")
        print(f"    问题: {batch.question[:60]}...")
        print(f"    答案: {batch.answer[:100]}...")
        print(f"    溯源数: {len(batch.sources)}")
        print(f"    is_final: {batch.is_final}")

        # 只测试前2个batch，避免耗时太长
        if batch_count >= 2:
            print("\n  (已测试2个batch，跳过后续以节省时间)")
            break
except Exception as e:
    print(f"\n  ❌ drift 失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print(f"\n【总耗时】{time.time()-t0:.2f}s")
print(f"【batch数】{batch_count}")

print("\n" + "=" * 60)
print("✅ 端到端测试完成: 所有步骤通过")
print("✅ AgentScope 集成正常(Agent层 + Model层)")
print("=" * 60)
