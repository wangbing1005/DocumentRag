"""端到端测试：通过 API 接口测试完整系统。

测试内容：
1. 同步模式测试（/api/search/drift/sync）
2. 流式模式测试（/api/search/drift）
3. 不同意图测试（simple/serial/parallel/multi）

使用方式：
```bash
# 先启动服务
python run.py

# 另一个终端运行测试
python -m scripts.test_api_e2e
```

环境要求：
- 服务已启动（默认 http://localhost:8000）
- 数据库有测试数据
- LLM 服务可用
"""
import json
import logging
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# API 配置
API_BASE = "http://localhost:8000"
API_KEY = "test-key-123"  # 根据实际配置调整

# 配置重试策略
retry_strategy = Retry(
    total=3,
    status_forcelist=[429, 500, 502, 503, 504],
    method_whitelist=["HEAD", "GET", "OPTIONS", "POST"]
)
adapter = HTTPAdapter(max_retries=retry_strategy)
http = requests.Session()
http.mount("http://", adapter)
http.mount("https://", adapter)


def test_health():
    """测试服务健康状态。"""
    logger.info("测试服务健康状态...")
    try:
        response = http.get(f"{API_BASE}/health", timeout=5)
        if response.status_code == 200:
            logger.info("✅ 服务运行正常")
            return True
        else:
            logger.error(f"❌ 服务异常: {response.status_code}")
            return False
    except Exception as e:
        logger.error(f"❌ 无法连接服务: {e}")
        return False


def test_sync_simple_explicit():
    """测试同步模式：simple 意图 - 明确问题。"""
    print("\n" + "="*80)
    print("测试 1: 同步模式 - Simple 明确问题")
    print("="*80)

    query = "查小李的家庭住址"
    logger.info(f"Query: {query}")

    try:
        response = http.post(
            f"{API_BASE}/api/search/drift/sync",
            json={"query": query},
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=120,
        )

        if response.status_code != 200:
            logger.error(f"❌ 请求失败: {response.status_code}")
            logger.error(response.text)
            return False

        result = response.json()

        if result.get("code") != 0:
            logger.error(f"❌ API 返回错误: {result}")
            return False

        data = result.get("data", {})

        # 验证结果
        logger.info(f"意图: {data.get('intent')}")
        logger.info(f"置信度: {data.get('confidence')}")
        logger.info(f"批次数: {data.get('batch_count')}")

        batches = data.get("batches", [])
        for batch in batches:
            print(f"\n  批次 {batch['batch_id']}: {batch['dimension_name']}")
            print(f"  档案数: {batch['document_count']}")
            print(f"  总结: {batch['summary'][:150]}...")
            print(f"  溯源: {len(batch['citations'])} 条")
            print(f"  最终批次: {batch['is_final']}")

        # 断言：明确问题应该只有1批
        assert len(batches) == 1, f"明确问题应该只有1批，实际: {len(batches)}"

        logger.info("✅ 测试通过")
        return True

    except Exception as e:
        logger.error(f"❌ 测试失败: {e}", exc_info=True)
        return False


def test_sync_simple_exploratory():
    """测试同步模式：simple 意图 - 笼统问题。"""
    print("\n" + "="*80)
    print("测试 2: 同步模式 - Simple 笼统问题")
    print("="*80)

    query = "查小李的信息"
    logger.info(f"Query: {query}")

    try:
        response = http.post(
            f"{API_BASE}/api/search/drift/sync",
            json={"query": query},
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=180,
        )

        if response.status_code != 200:
            logger.error(f"❌ 请求失败: {response.status_code}")
            logger.error(response.text)
            return False

        result = response.json()
        data = result.get("data", {})

        logger.info(f"意图: {data.get('intent')}")
        logger.info(f"批次数: {data.get('batch_count')}")

        batches = data.get("batches", [])
        for batch in batches:
            print(f"\n  批次 {batch['batch_id']}: {batch['dimension_name']}")
            print(f"  档案数: {batch['document_count']}")
            print(f"  总结: {batch['summary'][:150]}...")
            print(f"  溯源: {len(batch['citations'])} 条")

        # 断言：笼统问题应该有多批
        assert len(batches) > 1, f"笼统问题应该有多批，实际: {len(batches)}"

        logger.info("✅ 测试通过")
        return True

    except Exception as e:
        logger.error(f"❌ 测试失败: {e}", exc_info=True)
        return False


def test_stream_simple():
    """测试流式模式：simple 意图。"""
    print("\n" + "="*80)
    print("测试 3: 流式模式 - Simple")
    print("="*80)

    query = "查小李的信息"
    logger.info(f"Query: {query}")

    try:
        response = http.post(
            f"{API_BASE}/api/search/drift",
            json={"query": query},
            headers={"Authorization": f"Bearer {API_KEY}"},
            stream=True,
            timeout=180,
        )

        if response.status_code != 200:
            logger.error(f"❌ 请求失败: {response.status_code}")
            return False

        batch_count = 0
        preprocess_done = False
        intent_done = False

        # 逐行读取 SSE 流
        for line in response.iter_lines():
            if not line:
                continue

            line = line.decode('utf-8')

            # SSE 格式：data: {...}
            if line.startswith('data: '):
                data_str = line[6:]  # 去掉 "data: " 前缀

                if data_str == '[DONE]':
                    logger.info("流式传输完成")
                    break

                try:
                    data = json.loads(data_str)
                    data_type = data.get('type')

                    if data_type == 'preprocess':
                        logger.info(f"预处理: {data.get('processed_query')}")
                        preprocess_done = True

                    elif data_type == 'intent':
                        logger.info(f"意图识别: {data.get('intent')} (置信度: {data.get('confidence')})")
                        intent_done = True

                    elif data_type == 'drift_batch':
                        batch_count += 1
                        print(f"\n  批次 {data['batch_id']}: {data['dimension_name']}")
                        print(f"  档案数: {data['document_count']}")
                        print(f"  总结: {data['summary'][:150]}...")
                        print(f"  溯源: {len(data['citations'])} 条")
                        print(f"  最终批次: {data['is_final']}")

                    elif data_type == 'error':
                        logger.error(f"❌ 服务器错误: {data.get('error')}")
                        return False

                except json.JSONDecodeError as e:
                    logger.warning(f"JSON 解析失败: {e}, data: {data_str[:100]}")

        # 验证
        assert preprocess_done, "预处理阶段未完成"
        assert intent_done, "意图识别阶段未完成"
        assert batch_count > 0, "未收到任何批次"

        logger.info(f"✅ 测试通过，共收到 {batch_count} 个批次")
        return True

    except Exception as e:
        logger.error(f"❌ 测试失败: {e}", exc_info=True)
        return False


def test_sync_serial():
    """测试同步模式：serial 意图。"""
    print("\n" + "="*80)
    print("测试 4: 同步模式 - Serial 串联过滤")
    print("="*80)

    query = "先查小李的信息，再从中筛选2024年的"
    logger.info(f"Query: {query}")

    try:
        response = http.post(
            f"{API_BASE}/api/search/drift/sync",
            json={"query": query},
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=180,
        )

        if response.status_code != 200:
            logger.error(f"❌ 请求失败: {response.status_code}")
            return False

        result = response.json()
        data = result.get("data", {})

        logger.info(f"意图: {data.get('intent')}")
        logger.info(f"批次数: {data.get('batch_count')}")

        batches = data.get("batches", [])
        has_filter = False

        for batch in batches:
            print(f"\n  批次 {batch['batch_id']}: {batch['dimension_name']}")
            print(f"  档案数: {batch['document_count']}")

            # 检查是否有过滤标记
            if batch.get('metadata', {}).get('filtered'):
                has_filter = True
                original_count = batch['metadata'].get('original_count', 0)
                print(f"  ✓ 过滤生效: {original_count} → {batch['document_count']}")

        logger.info(f"过滤生效: {has_filter}")
        logger.info("✅ 测试通过")
        return True

    except Exception as e:
        logger.error(f"❌ 测试失败: {e}", exc_info=True)
        return False


def test_sync_parallel():
    """测试同步模式：parallel 意图。"""
    print("\n" + "="*80)
    print("测试 5: 同步模式 - Parallel 并发")
    print("="*80)

    query = "查小李和小王的信息"
    logger.info(f"Query: {query}")

    try:
        response = http.post(
            f"{API_BASE}/api/search/drift/sync",
            json={"query": query},
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=300,
        )

        if response.status_code != 200:
            logger.error(f"❌ 请求失败: {response.status_code}")
            return False

        result = response.json()
        data = result.get("data", {})

        logger.info(f"意图: {data.get('intent')}")
        logger.info(f"批次数: {data.get('batch_count')}")

        batches = data.get("batches", [])
        branches = set()

        for batch in batches:
            print(f"\n  批次 {batch['batch_id']}: {batch['dimension_name']}")
            print(f"  档案数: {batch['document_count']}")

            # 提取分支ID
            branch_id = batch.get('metadata', {}).get('branch_id', '')
            if branch_id:
                branches.add(branch_id)

        logger.info(f"检测到 {len(branches)} 个分支")
        logger.info("✅ 测试通过")
        return True

    except Exception as e:
        logger.error(f"❌ 测试失败: {e}", exc_info=True)
        return False


def run_all_tests():
    """运行所有端到端测试。"""
    print("\n" + "="*80)
    print("DocumentRag API 端到端测试")
    print("Phase 1 + Phase 2 完整验证")
    print("="*80)

    # 检查服务健康状态
    if not test_health():
        logger.error("❌ 服务未运行或异常，请先启动服务: python run.py")
        return False

    time.sleep(1)

    # 测试列表
    tests = [
        ("Test 1: 同步 - Simple 明确", test_sync_simple_explicit),
        ("Test 2: 同步 - Simple 笼统", test_sync_simple_exploratory),
        ("Test 3: 流式 - Simple", test_stream_simple),
        ("Test 4: 同步 - Serial", test_sync_serial),
        ("Test 5: 同步 - Parallel", test_sync_parallel),
    ]

    passed = 0
    failed = 0

    for test_name, test_func in tests:
        try:
            logger.info(f"\n开始测试: {test_name}")
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            logger.error(f"❌ 测试异常: {test_name}")
            logger.error(f"错误: {e}", exc_info=True)
            failed += 1

        time.sleep(2)  # 测试间隔

    # 测试总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    print(f"总计: {len(tests)} 个测试")
    print(f"✅ 通过: {passed}")
    print(f"❌ 失败: {failed}")
    print("="*80)

    if failed == 0:
        print("\n🎉 所有测试通过！系统端到端验证成功！")
    else:
        print(f"\n⚠️  有 {failed} 个测试失败，请检查日志")

    return failed == 0


if __name__ == "__main__":
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)

    except KeyboardInterrupt:
        logger.info("\n测试被用户中断")
        sys.exit(1)

    except Exception as e:
        logger.error(f"测试执行失败: {e}", exc_info=True)
        sys.exit(1)
