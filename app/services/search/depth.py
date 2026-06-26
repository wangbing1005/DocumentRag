"""深度检索:顺藤摸瓜。从结果抽线索→剪枝→带线索再检索,逐轮深挖。

客户反馈:
- 步数 >5(默认 8,硬上限 12,均可配)
- 每轮做"关联性分析",判断结论是否需要继续检索(收敛判定)
- 一批一批反馈:每轮 yield 一个 SearchBatch,后台继续下一轮(供流式接口)

纯逻辑(线索解析、剪枝、关联性判定、去重)可单测;LLM 抽线索与检索为副作用。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, Iterator, List, Optional

from ...config import AppConfig, get_config
from ...models import ArchiveDocument, Clue, SearchBatch, SearchPlan
from .breadth import BreadthSearcher

logger = logging.getLogger("documentrag.services.search.depth")

CLUE_PROMPT = """从下列档案中抽取可继续追查的线索,只输出 JSON 数组,不要解释。
每项 {{"type":"person|org|event|pending","value":"线索文本"}}
pending = 档案提到但缺原文的"未解之谜"(如提到某文号但无该文)。
档案:
{docs}
输出 JSON 数组:"""


def parse_clues(text: str) -> List[Clue]:
    """解析 LLM 抽取的线索 JSON 数组。纯函数,容错。"""
    if not text:
        return []
    data = None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                return []
    if not isinstance(data, list):
        return []
    clues: List[Clue] = []
    for item in data:
        if isinstance(item, dict) and item.get("value"):
            t = item.get("type", "event")
            if t not in ("person", "org", "event", "pending"):
                t = "event"
            clues.append(Clue(type=t, value=str(item["value"]).strip()))
    return clues


def relevance_score(clue_value: str, query: str, keywords: List[str]) -> float:
    """线索与原查询的关联度(0-1),用字符级重合 + 关键词命中估算。纯函数。

    用于剪枝:低于阈值的线索不追,防止漂移跑偏。
    (一阶段用规则;二阶段可换语义相似度/大模型判定。)
    """
    if not clue_value:
        return 0.0
    score = 0.0
    # 关键词命中
    for kw in keywords:
        if kw and (kw in clue_value or clue_value in kw):
            score += 0.5
    # 与 query 的字符重合率
    q_chars = set(query)
    c_chars = set(clue_value)
    if c_chars:
        overlap = len(q_chars & c_chars) / len(c_chars)
        score += 0.5 * overlap
    return min(score, 1.0)


def filter_clues(clues: List[Clue], query: str, keywords: List[str],
                 threshold: float, seen: set) -> List[Clue]:
    """剪枝 + 去重:保留关联度≥阈值、未追过、且本批不重复的线索。纯函数。"""
    out: List[Clue] = []
    picked: set = set()
    for c in clues:
        key = (c.type, c.value)
        if key in seen or key in picked:
            continue
        if relevance_score(c.value, query, keywords) >= threshold:
            out.append(c)
            picked.add(key)
    return out


def analyze_continuation(
    new_doc_count: int, new_clue_count: int, step: int, max_steps: int,
) -> Dict:
    """关联性分析:判断是否需要继续检索(收敛判定)。纯函数。

    返回 {continue: bool, reason: str}。停止条件:
    - 到达步数上限
    - 本轮无新档案 且 无新线索(已收敛)
    """
    if step >= max_steps:
        return {"continue": False, "reason": f"达到步数上限({max_steps})"}
    if new_doc_count == 0 and new_clue_count == 0:
        return {"continue": False, "reason": "无新增档案与线索,已收敛"}
    return {"continue": True, "reason": "仍有新线索可追"}


class DepthSearcher:
    """深度检索器:逐轮深挖,支持流式逐批产出。"""

    def __init__(self, config: Optional[AppConfig] = None,
                 breadth: Optional[BreadthSearcher] = None, llm=None):
        self.config = config or get_config()
        self.breadth = breadth or BreadthSearcher(self.config)
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            from ...llm import AgentScopeChatClient
            self._llm = AgentScopeChatClient(self.config.llm)
        return self._llm

    def _extract_clues(self, docs: List[ArchiveDocument]) -> List[Clue]:
        if not docs:
            return []
        docs_text = "\n".join(f"- {d.title}:{d.content[:150]}" for d in docs[:8])
        try:
            raw = self.llm.generate(CLUE_PROMPT.format(docs=docs_text), max_tokens=512, temperature=0.2)
            return parse_clues(raw)
        except Exception as e:
            logger.warning("线索抽取失败,深度检索止步本轮: %s", e)
            return []

    def search_stream(self, plan: SearchPlan, query: str,
                      top_k: Optional[int] = None) -> Iterator[SearchBatch]:
        """逐轮产出 SearchBatch(流式)。每轮:检索→产出一批→抽线索→关联性判定→决定是否继续。"""
        cfg = self.config.search
        max_steps = min(cfg.depth_max_steps, cfg.depth_hard_limit)  # 默认8,不超硬上限12
        seen_docs: set = set()
        seen_clues: set = set()

        # 第 1 轮:广度打底
        first = self.breadth.search(plan, query=query, top_k=top_k or cfg.top_k)
        new_first = [d for d in first if d.doc_id not in seen_docs]
        seen_docs.update(d.doc_id for d in new_first)
        # 批内去重:忽略 type,只按 value 去重
        raw_clues = self._extract_clues(new_first)
        seen_values = set()
        deduped = []
        for c in raw_clues:
            if c.value not in seen_values:
                seen_values.add(c.value)
                deduped.append(c)
        clues = filter_clues(deduped, query, plan.keywords,
                             cfg.relevance_threshold, seen_clues)
        decision = analyze_continuation(len(new_first), len(clues), 1, max_steps)
        yield SearchBatch(step=1, documents=new_first, clues=clues,
                          finished=not decision["continue"], reason=decision["reason"])
        if not decision["continue"]:
            return

        # 第 2..max_steps 轮:顺线索深挖
        for step in range(2, max_steps + 1):
            seen_clues.update((c.type, c.value) for c in clues)
            step_docs: List[ArchiveDocument] = []
            for clue in clues:
                if len(step_docs) >= cfg.depth_per_step_limit:
                    break
                sub = self.breadth.search(plan, query=clue.value, top_k=top_k or cfg.top_k)
                for d in sub:
                    if d.doc_id not in seen_docs:
                        seen_docs.add(d.doc_id)
                        step_docs.append(d)
            next_clues = filter_clues(self._extract_clues(step_docs), query, plan.keywords,
                                      cfg.relevance_threshold, seen_clues)
            decision = analyze_continuation(len(step_docs), len(next_clues), step, max_steps)
            yield SearchBatch(step=step, documents=step_docs, clues=next_clues,
                              finished=not decision["continue"], reason=decision["reason"])
            if not decision["continue"]:
                return
            clues = next_clues

    def search(self, plan: SearchPlan, query: str, top_k: Optional[int] = None):
        """非流式:聚合所有轮次,返回 (documents, trace)。"""
        all_docs: List[ArchiveDocument] = []
        trace: List[Dict] = []
        seen: set = set()
        for batch in self.search_stream(plan, query, top_k):
            for d in batch.documents:
                if d.doc_id not in seen:
                    seen.add(d.doc_id)
                    all_docs.append(d)
            trace.append({
                "step": batch.step,
                "new_docs": [d.doc_id for d in batch.documents],
                "clues": [f"{c.type}:{c.value}" for c in batch.clues],
                "finished": batch.finished,
                "reason": batch.reason,
            })
        return all_docs, trace
