"""Intent Classifier - 意图分类器 (基于 AgentScope 2.0)。

职责单一:传入 query,返回意图分类结果。可独立调用、独立测试。

意图四类:
- simple:   单条件直查
- serial:   先…再…,步骤依赖
- parallel: 或/和/排除,并行
- multi:    统计/若…则,组合

用法:
    classifier = IntentClassifier()
    result = classifier.classify("帮我查扈万泰的信息")
    print(result.intent)        # "simple"
    print(result.confidence)    # 0.95

命令行:
    python -m app.agents.intent_classifier "帮我查扈万泰的信息"
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from .base import BaseAgentScopeAgent

logger = logging.getLogger("documentrag.agents.intent_classifier")

VALID_INTENTS = ("simple", "serial", "parallel", "multi")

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


@dataclass
class ClassifyResult:
    """意图分类结果。

    对外:取 intent / confidence / reasoning 即可。
    对内:raw 保留 LLM 完整结构化输出(filters/steps/set_op/rewrites),供执行计划生成复用。
    """

    intent: str
    confidence: float
    reasoning: str = ""
    raw: Optional[Dict[str, Any]] = field(default=None)


# PLACEHOLDER_CLASSIFIER
