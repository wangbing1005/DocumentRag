"""完整测试脚本：Phase 1 + Phase 2 功能测试。

测试内容：
1. Phase 1: 统一漂移引擎
   - simple 意图：明确问题（单维度）
   - simple 意图：笼统问题（多维度）

2. Phase 2: 意图编排层
   - serial: 串联过滤
   - parallel: 并发交错
   - multi: 聚合统计

使用方式：
```bash
python -m scripts.test_complete_system
```

说明：
- 本测试需要数据库和 LLM 服务正常运行
- 建议先在小数据集上测试
- 可根据实际情况调整测试 query
"""
import logging
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.config import get_config
from app.agents.query_preprocess import QueryPreprocessAgent
from app.agents.intent_router import IntentRouterAgent
from app.services.search.intent_orchestrator import IntentOrchestrator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def print_batch(batch, prefix=""):
    """打印 DriftBatch 信息。"""
    print(f"\n{prefix}{'='*60}")
    print(f"{prefix}批次 {batch.batch_id}: {batch.dimension_name}")
    print(f"{prefix}{'='*60}")
    print(f"{prefix}档案数: {batch.document_count}")
    print(f"{prefix}总结: {batch.summary[:200]}...")
    print(f"{prefix}溯源: {len(batch.citations)} 条")
    if batch.citations:
        print(f"{prefix}示例溯源:")
        for i, cit in enumerate(batch.citations[:2], 1):
            print(f"{prefix}  [{i}] {cit.claim}")
            print(f"{prefix}      来源: {cit.doc_title}")
            print(f"{prefix}      证据: {cit.evidence[:80]}...")
    print(f"{prefix}是否最后一批: {batch.is_final}")
    if batch.metadata:
        print(f"{prefix}元数据: {batch.metadata}")


def test_simple_explicit():
    """测试 simple 意图：明确问题（单维度，1轮漂移）。"""
    print("\n" + "="*80)
    print("测试 1: Simple 意图 - 明确问题")
    print("="*80)

    query = "查小李的家庭住址"
    logger.info(f"测试 query: {query}")

    # 预处理 + 意图识别
    preprocessor = QueryPreprocessAgent()
    intent_router = IntentRouterAgent()

    preprocess_result = preprocessor.process(query)
    intent_result = intent_router.route(preprocess_result)

    logger.info(f"意图识别结果: {intent_result.intent}")

    # 执行编排
    orchestrator = IntentOrchestrator()
    batch_count = 0

    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print_batch(batch, prefix="  ")

    print(f"\n✅ 测试完成，共 {batch_count} 轮漂移")
    assert batch_count == 1, f"明确问题应该只有1轮漂移，实际: {batch_count}"


def test_simple_exploratory():
    """测试 simple 意图：笼统问题（多维度，N轮漂移）。"""
    print("\n" + "="*80)
    print("测试 2: Simple 意图 - 笼统问题")
    print("="*80)

    query = "查小李的信息"
    logger.info(f"测试 query: {query}")

    # 预处理 + 意图识别
    preprocessor = QueryPreprocessAgent()
    intent_router = IntentRouterAgent()

    preprocess_result = preprocessor.process(query)
    intent_result = intent_router.route(preprocess_result)

    logger.info(f"意图识别结果: {intent_result.intent}")

    # 执行编排
    orchestrator = IntentOrchestrator()
    batch_count = 0

    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print_batch(batch, prefix="  ")

    print(f"\n✅ 测试完成，共 {batch_count} 轮漂移")
    assert batch_count > 1, f"笼统问题应该有多轮漂移，实际: {batch_count}"


def test_serial():
    """测试 serial 意图：串联过滤。"""
    print("\n" + "="*80)
    print("测试 3: Serial 意图 - 串联过滤")
    print("="*80)

    query = "先查小李的信息，再从中筛选2024年的"
    logger.info(f"测试 query: {query}")

    # 预处理 + 意图识别
    preprocessor = QueryPreprocessAgent()
    intent_router = IntentRouterAgent()

    preprocess_result = preprocessor.process(query)
    intent_result = intent_router.route(preprocess_result)

    logger.info(f"意图识别结果: {intent_result.intent}")

    # 执行编排
    orchestrator = IntentOrchestrator()
    batch_count = 0

    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print_batch(batch, prefix="  ")

        # 检查是否有过滤标记
        if batch.metadata.get("filtered"):
            print(f"  ✓ 过滤生效: {batch.metadata['original_count']} → {batch.document_count}")

    print(f"\n✅ 测试完成，共 {batch_count} 轮漂移（过滤后）")


def test_parallel():
    """测试 parallel 意图：并发交错。"""
    print("\n" + "="*80)
    print("测试 4: Parallel 意图 - 并发交错")
    print("="*80)

    query = "查小李和小王的信息"
    logger.info(f"测试 query: {query}")

    # 预处理 + 意图识别
    preprocessor = QueryPreprocessAgent()
    intent_router = IntentRouterAgent()

    preprocess_result = preprocessor.process(query)
    intent_result = intent_router.route(preprocess_result)

    logger.info(f"意图识别结果: {intent_result.intent}")

    # 执行编排
    orchestrator = IntentOrchestrator()
    batch_count = 0
    branches = set()

    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print_batch(batch, prefix="  ")

        # 记录分支ID
        branch_id = batch.metadata.get("branch_id", "")
        if branch_id:
            branches.add(branch_id)

    print(f"\n✅ 测试完成，共 {batch_count} 轮漂移，{len(branches)} 个分支")


def test_multi_list():
    """测试 multi 意图：聚合统计 + 列表（不走引擎）。"""
    print("\n" + "="*80)
    print("测试 5: Multi 意图 - 聚合统计 + 列表")
    print("="*80)

    query = "统计各部门档案数，超过50的列出清单"
    logger.info(f"测试 query: {query}")

    # 预处理 + 意图识别
    preprocessor = QueryPreprocessAgent()
    intent_router = IntentRouterAgent()

    preprocess_result = preprocessor.process(query)
    intent_result = intent_router.route(preprocess_result)

    logger.info(f"意图识别结果: {intent_result.intent}")

    # 执行编排
    orchestrator = IntentOrchestrator()
    batch_count = 0
    has_stats = False
    has_list = False

    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print_batch(batch, prefix="  ")

        # 检查类型
        batch_type = batch.metadata.get("type", "")
        if batch_type == "aggregation":
            has_stats = True
        elif batch_type == "list":
            has_list = True

    print(f"\n✅ 测试完成，共 {batch_count} 轮漂移")
    print(f"  - 统计结果: {'✓' if has_stats else '✗'}")
    print(f"  - 清单输出: {'✓' if has_list else '✗'}")


def test_multi_info():
    """测试 multi 意图：聚合统计 + 信息查询（走引擎）。"""
    print("\n" + "="*80)
    print("测试 6: Multi 意图 - 聚合统计 + 信息查询")
    print("="*80)

    query = "统计各部门档案数，超过50的查该部门详细情况"
    logger.info(f"测试 query: {query}")

    # 预处理 + 意图识别
    preprocessor = QueryPreprocessAgent()
    intent_router = IntentRouterAgent()

    preprocess_result = preprocessor.process(query)
    intent_result = intent_router.route(preprocess_result)

    logger.info(f"意图识别结果: {intent_result.intent}")

    # 执行编排
    orchestrator = IntentOrchestrator()
    batch_count = 0

    for batch in orchestrator.orchestrate(preprocess_result, intent_result):
        batch_count += 1
        print_batch(batch, prefix="  ")

    print(f"\n✅ 测试完成，共 {batch_count} 轮漂移")


def run_all_tests():
    """运行所有测试。"""
    print("\n" + "="*80)
    print("DocumentRag 完整系统测试")
    print("Phase 1: 统一漂移引擎 + Phase 2: 意图编排层")
    print("="*80)

    tests = [
        ("Test 1: Simple - 明确问题", test_simple_explicit),
        ("Test 2: Simple - 笼统问题", test_simple_exploratory),
        ("Test 3: Serial - 串联过滤", test_serial),
        ("Test 4: Parallel - 并发交错", test_parallel),
        ("Test 5: Multi - 列表输出", test_multi_list),
        ("Test 6: Multi - 信息查询", test_multi_info),
    ]

    passed = 0
    failed = 0

    for test_name, test_func in tests:
        try:
            logger.info(f"\n开始测试: {test_name}")
            test_func()
            passed += 1
        except Exception as e:
            logger.error(f"❌ 测试失败: {test_name}")
            logger.error(f"错误: {e}", exc_info=True)
            failed += 1

    # 测试总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    print(f"总计: {len(tests)} 个测试")
    print(f"✅ 通过: {passed}")
    print(f"❌ 失败: {failed}")
    print("="*80)

    if failed == 0:
        print("\n🎉 所有测试通过！")
    else:
        print(f"\n⚠️  有 {failed} 个测试失败，请检查日志")

    return failed == 0


if __name__ == "__main__":
    try:
        # 检查配置
        config = get_config()
        logger.info("配置加载成功")
        logger.info(f"数据库: {config.seekdb.host}:{config.seekdb.port}")
        logger.info(f"LLM: {config.llm.api_base}")

        # 运行所有测试
        success = run_all_tests()

        sys.exit(0 if success else 1)

    except Exception as e:
        logger.error(f"测试执行失败: {e}", exc_info=True)
        sys.exit(1)
