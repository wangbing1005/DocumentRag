"""意图识别:用户查询 → 结构化执行计划 SearchPlan。

流程:LLM 按固定 JSON 输出意图 → 解析 → normalize 为 SearchPlan;
LLM 不可用/解析失败 → 正则降级为 simple 意图,保证检索不中断。
parse_json / normalize_plan / fallback_plan 为纯函数,可单测。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional

from ...constants import STOPWORDS
from ...models import SearchPlan, SearchStep

logger = logging.getLogger("documentrag.services.search.intent")

VALID_INTENTS = {"simple", "serial", "parallel", "multi"}

INTENT_PROMPT = """你是档案检索意图分析专家。把用户查询解析为 JSON,只输出 JSON,不要解释。
字段:
- intent: simple(单条件直查) / serial(先…再…,步骤依赖) / parallel(或/和/排除,并行) / multi(统计/若…则,组合)
- keywords: 2-5个核心关键词
- entities: 人名/机构/事件
- filters: {{"zrz":责任者, "rm":人名, "time_range":{{"gte":起,"lte":止}}, "exclude":[排除词]}},识别不到就空
- rewrites: 同义/旧称改写后的等价查询数组
- set_op: 仅 parallel 时给,union(或/任一满足) | intersect(和/同时满足),默认 union
- steps: 仅多步时给,≤3步,每步 {{"id":1,"query":"","mode":"serial|parallel","depends_on":null,"condition":"","exclude":[]}}

用户查询:"{query}"
输出 JSON:"""


def parse_json(text: str) -> Optional[Dict]:
    """从 LLM 输出中提取首个 JSON 对象。纯函数。"""
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _norm_steps(raw_steps) -> List[SearchStep]:
    steps: List[SearchStep] = []
    if not isinstance(raw_steps, list):
        return steps
    for i, s in enumerate(raw_steps[:3], 1):  # 硬上限 3 步
        if not isinstance(s, dict):
            continue
        steps.append(SearchStep(
            id=int(s.get("id", i)),
            query=str(s.get("query", "")).strip(),
            mode=s.get("mode") if s.get("mode") in ("serial", "parallel") else "serial",
            depends_on=s.get("depends_on") if isinstance(s.get("depends_on"), int) else None,
            condition=str(s.get("condition", "") or ""),
            exclude=[str(x) for x in s.get("exclude", []) if x] if isinstance(s.get("exclude"), list) else [],
        ))
    return steps


def normalize_plan(data: Dict, query: str) -> SearchPlan:
    """把 LLM 输出的 dict 规整为 SearchPlan,字段缺失/非法时取安全默认。纯函数。"""
    intent = data.get("intent")
    if intent not in VALID_INTENTS:
        intent = "simple"

    def _str_list(v) -> List[str]:
        return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []

    filters = data.get("filters") if isinstance(data.get("filters"), dict) else {}
    set_op = data.get("set_op") if data.get("set_op") in ("union", "intersect") else "union"
    plan = SearchPlan(
        intent=intent,
        keywords=_str_list(data.get("keywords")) or fallback_keywords(query),
        entities=_str_list(data.get("entities")),
        rewrites=_str_list(data.get("rewrites")),
        filters=filters,
        steps=_norm_steps(data.get("steps")),
        set_op=set_op,
    )
    # parallel/multi 依赖步骤分支;没给步骤则退化为 simple,避免编排空转。
    # serial 不强制 steps:深度检索以原查询为种子顺藤摸瓜,不依赖显式步骤。
    if plan.intent in ("parallel", "multi") and not plan.steps:
        plan.intent = "simple"
    return plan


def fallback_keywords(query: str, max_kw: int = 5) -> List[str]:
    """提取中文实词(去停用词),供降级与关键词缺省。

    优先用 jieba 词性标注(posseg)按词性保留实词(人名/地名/机构/名词/专名等),
    天然剔除动词(查/帮)、代词(我)、数词(一下)等口语虚词;
    posseg 不可用时退化为 jieba 精确切分 + 停用词过滤;再不行用纯正则兜底。
    主路径关键词由 LLM 给出,本函数仅用于降级或缺省。
    """
    query = query or ""
    if not query.strip():
        return []

    # 优先:词性标注,按实词词性保留
    words = _posseg_keywords(query)
    if words is None:
        # 退化:精确切分 + 停用词过滤
        cut = _jieba_cut(query)
        if cut is None:
            cut = _regex_cut(query)
        words = [w.strip() for w in cut]

    out: List[str] = []
    for w in words:
        w = w.strip()
        if len(w) >= 2 and w not in STOPWORDS and w not in out:
            out.append(w)
    if out:
        return out[:max_kw]

    en = re.findall(r"[a-zA-Z0-9]{2,}", query)
    if en:
        return en[:max_kw]
    return [query.strip()]


# 实词词性:名词族(n开头:nr人名/ns地名/nt机构/nz专名/n普通名词...)、
# 动词族(v开头:含"任免/通知"等公文动名兼类词)、j简称、i成语、l习用语、eng英文。
# 口语功能动词(查/帮/找/想等)由 STOPWORDS 在调用方统一兜底剔除,故此处保留 v 类,
# 仅排除代词(r)/数词(m)/助词(u)/介词(p)/连词(c)/副词(d)等纯虚词。
_KEEP_FLAG_PREFIXES = ("n", "v", "j", "i", "l")
# 人名前易粘连的单字动词(jieba 偶将"查张三"整体标为人名),清洗时剥离
_NAME_PREFIX_NOISE = ("查", "找", "看", "问", "帮", "请", "搜")


def _clean_person_name(word: str) -> str:
    """剥离人名词被粘连的单字动词前缀,如"查张三"→"张三"。只剥一层,避免过度切割。"""
    if len(word) >= 3 and word[0] in _NAME_PREFIX_NOISE:
        return word[1:]
    return word


def _posseg_keywords(query: str) -> Optional[List[str]]:
    """jieba 词性标注提取实词关键词;不可用返回 None。"""
    try:
        import jieba.posseg as pseg
    except ImportError:
        return None
    try:
        words: List[str] = []
        for w in pseg.cut(query):
            flag, word = w.flag, w.word.strip()
            if not word:
                continue
            if not (flag == "eng" or flag.startswith(_KEEP_FLAG_PREFIXES)):
                continue
            if flag.startswith("nr"):
                word = _clean_person_name(word)
            words.append(word)
        return words
    except Exception:
        return None


def _jieba_cut(query: str) -> Optional[List[str]]:
    """jieba 分词;不可用返回 None。"""
    try:
        import jieba
    except ImportError:
        return None
    try:
        return [w for w in jieba.cut(query) if w.strip()]
    except Exception:
        return None


def _regex_cut(query: str) -> List[str]:
    """无分词器的兜底:停用词当切分点,切出连续汉字段。纯函数。"""
    delims = sorted(STOPWORDS, key=len, reverse=True)
    pattern = "|".join(re.escape(d) for d in delims)
    segments = re.split(pattern, query) if pattern else [query]
    words: List[str] = []
    for seg in segments:
        words.extend(re.findall(r"[一-龥]{2,}", seg))
    return words


def fallback_plan(query: str) -> SearchPlan:
    """不依赖大模型的兜底:simple 意图 + 正则关键词。纯函数。"""
    return SearchPlan(intent="simple", keywords=fallback_keywords(query), rewrites=[query])


def recognize_intent(query: str, llm) -> SearchPlan:
    """识别意图。llm 为大模型客户端;失败则降级。"""
    if llm is None:
        return fallback_plan(query)
    try:
        raw = llm.generate(INTENT_PROMPT.format(query=query), max_tokens=512, temperature=0.1)
        data = parse_json(raw)
        if data:
            return normalize_plan(data, query)
        logger.warning("意图 JSON 解析失败,降级: %s", raw[:120] if raw else "")
    except Exception as e:
        logger.warning("意图识别调用失败,降级: %s", e)
    return fallback_plan(query)
