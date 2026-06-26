"""广度检索:seekdb 三路独立召回 + RRF 融合(求"全"且"准")。

源头要"挖到所有相关",单条 SQL 把向量塞进 SELECT 只打分是不够的——向量不进
召回、不参与排序,语义相关但不含字面词的档案根本进不了候选集。改为三路独立召回:

- 全文路:MATCH(raw_text) AGAINST(关键词)  —— 用切好的关键词,不用整句,去除"信息/查"等噪音
- 关键词路:ztm/rm/zrz LIKE 关键词        —— 人名/题名精确命中,保证专名不被淹没
- 向量路:ORDER BY l2_distance(vector, q) —— 语义召回,捞回字面不含但语义相关的档案

三路各取候选后用 RRF(Reciprocal Rank Fusion)融合:score += weight/(rank+K),
不依赖跨尺度归一化,鲁棒;向量路权重加倍(语义优先)。融合后按 wjjdh 回表取完整数据
(单表,无需 JOIN)。filters 与 restrict_ids 三路一致施加,保证过滤/串联约束不被绕过。

- 全部参数化,防注入;任一路失败或为空不影响其它路;无结果返回空列表,不伪造。
- 向量路失败(向量化异常/列为空)会显式告警,不静默假装向量在工作。
- SQL 构造与 RRF/回表逻辑分离,便于单测。
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from ...config import AppConfig, get_config
from ...constants import ALLOWED_FILTER_FIELDS, SELECT_COLS
from ...db import get_connection
from ...llm import EmbeddingClient, to_sql_vector
from ...models import ArchiveDocument, RetrievalResult, SearchPlan

logger = logging.getLogger("documentrag.services.search.breadth")

_LIKE_COLS = ("ztm", "rm", "zrz")  # 关键词模糊匹配字段

# RRF(Reciprocal Rank Fusion)融合:score += weight / (rank + RRF_K)
# 调整权重:关键词路(精确匹配)最高,向量路(容易引入噪音)降权
RRF_K = 60
RRF_W_KEYWORD = 2.0   # 人名/题名精确匹配最可靠,提高权重
RRF_W_FULLTEXT = 1.0  # 全文检索保持中等权重
RRF_W_VECTOR = 0.5    # 向量语义召回降低权重(减少噪音档案)


def _accumulate_rrf(scores: Dict[str, float], ranked_ids: List[str], weight: float) -> None:
    """把单路召回结果按排名累加 RRF 贡献到 scores(原地)。rank 从 1 开始。"""
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if not doc_id:
            continue
        scores[doc_id] = scores.get(doc_id, 0.0) + weight / (rank + RRF_K)


def _escape_like(s: str) -> str:
    """转义 SQL LIKE 通配符 % 和 _"""
    return s.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_')


def build_filter_clause(filters: Optional[Dict]) -> Tuple[str, List]:
    """filters → WHERE 片段 + 参数(参数化)。不含前导 AND。纯函数。

    支持:
    - 白名单字段(zrz/rm/wh)用 LIKE 模糊匹配,适配 rm 字段含多人名(如"A、B、C")
    - cwsj 是字符串日期(如"2026年1月31日"),time_range 用前缀匹配支持单年/年范围
    - exclude / 未知字段 不在 SQL 处理(避免注入)
    """
    if not filters:
        return "", []
    clauses: List[str] = []
    params: List = []
    for field, value in filters.items():
        if field == "time_range" and isinstance(value, dict):
            # cwsj 形如"2026年1月31日";LLM 通常给单年(gte==lte)。
            # 单年 → cwsj LIKE 'YYYY%';多年范围 → 拆成多个 LIKE 用 OR(年份范围一般≤几年)。
            gte = _extract_year(value.get("gte"))
            lte = _extract_year(value.get("lte"))
            if gte is None and lte is None:
                continue
            lo, hi = (gte or lte), (lte or gte)
            try:
                lo_i, hi_i = int(lo), int(hi)
            except (TypeError, ValueError):
                continue
            if lo_i > hi_i or hi_i - lo_i > 50:
                # 防止异常范围(超过50年的范围视为无效,避免生成超长 SQL)
                continue
            year_clauses = []
            for y in range(lo_i, hi_i + 1):
                year_clauses.append("cwsj LIKE %s ESCAPE '\\\\'")
                params.append(f"{y}%")
            clauses.append("(" + " OR ".join(year_clauses) + ")")
        elif field in ALLOWED_FILTER_FIELDS and value:
            # 用 LIKE 模糊匹配,适配 rm 字段可能含多人名串(如"宋平、李长春、…")
            # value 可能是字符串或 list(LLM 常把人名返回成 ["余文杰"]),统一成多值 OR
            values = value if isinstance(value, (list, tuple)) else [value]
            sub = []
            for v in values:
                v = str(v).strip()
                if not v:
                    continue
                sub.append(f"{field} LIKE %s ESCAPE '\\\\'")
                params.append(f"%{_escape_like(v)}%")
            if sub:
                clauses.append("(" + " OR ".join(sub) + ")" if len(sub) > 1 else sub[0])
    return " AND ".join(clauses), params


def _extract_year(v) -> Optional[str]:
    """从值里提取4位年份。'2026' / '2026年' / 2026 都能识别;无效返回 None。"""
    if v is None or v == "":
        return None
    import re as _re
    m = _re.search(r"(\d{4})", str(v))
    return m.group(1) if m else None


def _row_to_doc(row: Dict) -> ArchiveDocument:
    return ArchiveDocument(
        doc_id=str(row.get("wjjdh", "")),
        title=str(row.get("ztm", "") or ""),
        content=str(row.get("content", "") or "")[:500],
        date=str(row.get("cwsj", "") or ""),
        metadata=dict(row),  # 保留原始行,供 exclude/调试使用
    )


def _normalize(values: List[float], invert: bool = False) -> List[float]:
    """min-max 归一化到 [0,1]。invert=True 时大值变小(用于距离)。纯函数。"""
    if not values:
        return []
    lo, hi = min(values), max(values)
    norm = [1.0] * len(values) if hi == lo else [(v - lo) / (hi - lo) for v in values]
    return [1.0 - x for x in norm] if invert else norm


def merge_rows(rows: List[Dict]) -> Dict[str, RetrievalResult]:
    """混合查询返回的行 → 按档号去重的结果池(记录 ft_score/vec_dist/关键词命中)。纯函数。"""
    pool: Dict[str, RetrievalResult] = {}
    for row in rows:
        doc_id = str(row.get("wjjdh", ""))
        if not doc_id:
            continue
        if doc_id not in pool:
            pool[doc_id] = RetrievalResult(document=_row_to_doc(row))
        r = pool[doc_id]
        if row.get("ft_score") is not None:
            r.fulltext_score = max(r.fulltext_score, float(row.get("ft_score") or 0.0))
        if row.get("vec_dist") is not None:
            d = float(row.get("vec_dist"))
            r.vector_distance = d if r.vector_distance == 0.0 else min(r.vector_distance, d)
        if row.get("kw_hit"):
            r.keyword_hit = True
    return pool


def rerank(
    pool: Dict[str, RetrievalResult],
    top_k: int,
    w_fulltext: float = 0.5,
    w_vector: float = 0.4,
    w_keyword: float = 0.1,
) -> List[RetrievalResult]:
    """融合重排:全文分(归一)+ 向量距离(归一反转)+ 关键词命中。返回前 top_k。纯函数。"""
    results = list(pool.values())
    if not results:
        return []
    ft = _normalize([r.fulltext_score for r in results])
    vec = _normalize([r.vector_distance for r in results], invert=True)
    for i, r in enumerate(results):
        r.final_score = w_fulltext * ft[i] + w_vector * vec[i] + w_keyword * (1.0 if r.keyword_hit else 0.0)
    results.sort(key=lambda r: r.final_score, reverse=True)
    return results[:top_k]


def apply_exclude(pool: Dict[str, RetrievalResult], exclude: List[str]) -> Dict[str, RetrievalResult]:
    """并联意图的排除:题名/正文含排除词的剔除。纯函数。"""
    if not exclude:
        return pool
    kept = {}
    for k, r in pool.items():
        text = (r.document.title or "") + (r.document.content or "")
        if not any(ex and ex in text for ex in exclude):
            kept[k] = r
    return kept


class BreadthSearcher:
    """广度检索器:seekdb 三路独立召回(全文/关键词/向量)+ RRF 融合。"""

    def __init__(self, config: Optional[AppConfig] = None, embedder: Optional[EmbeddingClient] = None):
        self.config = config or get_config()
        self.table = self.config.seekdb.table
        self._embedder = embedder

    @property
    def embedder(self) -> EmbeddingClient:
        if self._embedder is None:
            self._embedder = EmbeddingClient(self.config.embedding)
        return self._embedder

    def _build_fulltext_sql(self, query_text: str, filt: str, filt_params: List,
                            restrict_ids: Optional[List[str]], limit: int) -> Tuple[str, List]:
        """全文路:MATCH(raw_text) AGAINST(关键词) 召回,按全文相关度排序。"""
        params: List = [query_text, query_text]
        sql = (f"SELECT wjjdh, MATCH(raw_text) AGAINST(%s) AS ft_score "
               f"FROM {self.table} WHERE MATCH(raw_text) AGAINST(%s)")
        sql, params = self._append_constraints(sql, params, filt, filt_params, restrict_ids)
        sql += f" ORDER BY ft_score DESC LIMIT {int(limit)}"
        return sql, params

    def _build_keyword_sql(self, keywords: List[str], filt: str, filt_params: List,
                           restrict_ids: Optional[List[str]], limit: int) -> Tuple[str, List]:
        """关键词路:题名/人名/责任者 LIKE 精确命中(专名召回的命门)。"""
        kw_conds, params = [], []
        for kw in keywords:
            for col in _LIKE_COLS:
                kw_conds.append(f"{col} LIKE %s ESCAPE '\\\\'")
                params.append(f"%{_escape_like(kw)}%")
        if not kw_conds:
            return "", []
        sql = f"SELECT wjjdh FROM {self.table} WHERE (" + " OR ".join(kw_conds) + ")"
        sql, params = self._append_constraints(sql, params, filt, filt_params, restrict_ids)
        sql += f" LIMIT {int(limit)}"
        return sql, params

    def _build_vector_sql(self, vector_literal: str, filt: str, filt_params: List,
                          restrict_ids: Optional[List[str]], limit: int) -> Tuple[str, List]:
        """向量路:ANN 近邻召回,语义相关优先(seekdb APPROXIMATE 近似检索)。"""
        params: List = [vector_literal]
        sql = (f"SELECT wjjdh, l2_distance(vector, %s) AS vec_dist "
               f"FROM {self.table} WHERE vector IS NOT NULL")
        sql, params = self._append_constraints(sql, params, filt, filt_params, restrict_ids)
        sql += f" ORDER BY vec_dist ASC APPROXIMATE LIMIT {int(limit)}"
        return sql, params

    @staticmethod
    def _append_constraints(sql: str, params: List, filt: str, filt_params: List,
                            restrict_ids: Optional[List[str]]) -> Tuple[str, List]:
        """三路共用:叠加 filters 与 restrict_ids(串联意图限定档号集),参数顺序与 SQL 对齐。"""
        if filt:
            sql += " AND " + filt
            params = params + list(filt_params)
        if restrict_ids:
            placeholders = ", ".join(["%s"] * len(restrict_ids))
            sql += f" AND wjjdh IN ({placeholders})"
            params = params + list(restrict_ids)
        return sql, params

    def _build_fetch_sql(self, doc_ids: List[str]) -> Tuple[str, List]:
        """回表:按融合后的档号取完整数据(单表,无需 JOIN)。"""
        placeholders = ", ".join(["%s"] * len(doc_ids))
        sql = f"SELECT {SELECT_COLS} FROM {self.table} WHERE wjjdh IN ({placeholders})"
        return sql, list(doc_ids)

    def search(
        self, plan: SearchPlan, query: Optional[str] = None,
        top_k: Optional[int] = None, restrict_ids: Optional[List[str]] = None,
    ) -> List[ArchiveDocument]:
        """执行广度检索:三路独立召回(全文/关键词/向量)→ RRF 融合 → 回表取数据。

        plan 提供 keywords/rewrites/filters;query 缺省用 plan 第一个查询。
        - 全文路用 keywords 拼接的关键词串(去整句噪音),并对原 query + rewrites 各跑一次。
        - 关键词路、向量路按查询执行;向量路对原 query + rewrites 各取近邻。
        restrict_ids:串联意图中限定在前序档号集合内。无结果返回空列表。
        """
        cfg = self.config.search
        top_k = top_k or cfg.top_k
        recall_limit = cfg.recall_limit
        base_query = query or (plan.keywords[0] if plan.keywords else "")
        queries = _dedup([base_query] + plan.rewrites)
        if not any(queries):
            return []

        keywords = plan.keywords or [base_query]
        kw_text = " ".join(_dedup(keywords)).strip() or base_query
        filt_clause, filt_params = build_filter_clause(plan.filters)
        # 三路融合:rrf_scores[wjjdh] 累加各路 RRF 贡献
        rrf_scores: Dict[str, float] = {}
        keyword_hit_count = 0  # 记录关键词路命中数

        with get_connection(self.config.seekdb) as conn:
            with conn.cursor() as cur:
                # 关键词路:精确命中,只需跑一次(keywords 已含全部专名)
                keyword_hit_count = self._recall_keyword(
                    cur, keywords, filt_clause, filt_params,
                    restrict_ids, recall_limit, rrf_scores
                )
                # 全文路 + 向量路:对原查询及各改写分别召回(提升覆盖)
                for q in queries:
                    if not q:
                        continue
                    ft_q = kw_text if q == base_query else q
                    self._recall_fulltext(cur, ft_q, filt_clause, filt_params,
                                          restrict_ids, recall_limit, rrf_scores)
                    vec_lit = self._encode_safe(q)
                    if vec_lit is not None:
                        self._recall_vector(cur, vec_lit, filt_clause, filt_params,
                                            restrict_ids, recall_limit, rrf_scores)

                if not rrf_scores:
                    return []

                # 早退判断:如果关键词路0命中,说明数据库没有精确匹配的档案
                # 此时剩下的全是向量语义噪音(主题相似但实体不同),直接返回空
                if keyword_hit_count == 0:
                    logger.warning(
                        "关键词路0命中,总召回%d条全为向量/全文噪音,判定为无相关档案,早退",
                        len(rrf_scores)
                    )
                    return []

                # 取融合分 top(回表前先按 RRF 截断,回表数量受控)
                top_ids = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)
                top_ids = top_ids[: max(top_k, recall_limit)]
                pool = self._fetch_docs(cur, top_ids, rrf_scores)

        pool = apply_exclude(pool, plan.filters.get("exclude", []) if plan.filters else [])
        ranked = sorted(pool.values(), key=lambda r: r.final_score, reverse=True)[:top_k]
        out: List[ArchiveDocument] = []
        for r in ranked:
            r.document.score = r.final_score  # 回填融合分,供上层 rerank/质量评估使用
            out.append(r.document)
        return out

    def _recall_fulltext(self, cur, query_text: str, filt: str, filt_params: List,
                         restrict_ids: Optional[List[str]], limit: int,
                         rrf_scores: Dict[str, float]) -> None:
        sql, params = self._build_fulltext_sql(query_text, filt, filt_params, restrict_ids, limit)
        rows = self._run(cur, sql, params)
        logger.info("[召回·全文] 命中 %d 条", len(rows))
        _accumulate_rrf(rrf_scores, [str(r.get("wjjdh", "")) for r in rows], RRF_W_FULLTEXT)

    def _recall_keyword(self, cur, keywords: List[str], filt: str, filt_params: List,
                        restrict_ids: Optional[List[str]], limit: int,
                        rrf_scores: Dict[str, float]) -> int:
        """关键词路召回,返回命中条数"""
        sql, params = self._build_keyword_sql(keywords, filt, filt_params, restrict_ids, limit)
        if not sql:
            logger.info("[召回·关键词] 无关键词,跳过")
            return 0
        rows = self._run(cur, sql, params)
        logger.info("[召回·关键词] 命中 %d 条 (keywords=%s)", len(rows), keywords)
        _accumulate_rrf(rrf_scores, [str(r.get("wjjdh", "")) for r in rows], RRF_W_KEYWORD)
        return len(rows)

    def _recall_vector(self, cur, vector_literal: str, filt: str, filt_params: List,
                       restrict_ids: Optional[List[str]], limit: int,
                       rrf_scores: Dict[str, float]) -> None:
        sql, params = self._build_vector_sql(vector_literal, filt, filt_params, restrict_ids, limit)
        rows = self._run(cur, sql, params)
        logger.info("[召回·向量] 命中 %d 条", len(rows))
        _accumulate_rrf(rrf_scores, [str(r.get("wjjdh", "")) for r in rows], RRF_W_VECTOR)

    def _fetch_docs(self, cur, doc_ids: List[str],
                    rrf_scores: Dict[str, float]) -> Dict[str, RetrievalResult]:
        """回表取完整数据,并把 RRF 融合分写入 final_score。"""
        if not doc_ids:
            return {}
        sql, params = self._build_fetch_sql(doc_ids)
        rows = self._run(cur, sql, params)
        pool: Dict[str, RetrievalResult] = {}
        for row in rows:
            doc_id = str(row.get("wjjdh", ""))
            if not doc_id:
                continue
            r = RetrievalResult(document=_row_to_doc(row))
            r.final_score = rrf_scores.get(doc_id, 0.0)
            pool[doc_id] = r
        return pool

    def _encode_safe(self, q: str) -> Optional[str]:
        try:
            return to_sql_vector(self.embedder.encode(q))
        except Exception as e:
            # 向量路是召回主力,失败必须显式可见,不静默假装向量在工作
            logger.error("向量化失败,本次向量路未生效(召回退化为全文+关键词): %s", e)
            return None

    def _run(self, cur, sql: str, params: List) -> List[Dict]:
        try:
            cur.execute(sql, params)
            return list(cur.fetchall())
        except Exception as e:
            logger.error("混合检索 SQL 执行失败: %s | SQL=%s", e, sql)
            return []


def _dedup(items: List[str]) -> List[str]:
    out: List[str] = []
    for x in items:
        if x and x not in out:
            out.append(x)
    return out


def _merge_result(dst: RetrievalResult, src: RetrievalResult) -> None:
    """多查询命中同一档案时合并得分(取更优),记录多查询命中。"""
    dst.fulltext_score = max(dst.fulltext_score, src.fulltext_score)
    if src.vector_distance:
        dst.vector_distance = src.vector_distance if dst.vector_distance == 0.0 else min(dst.vector_distance, src.vector_distance)
    dst.keyword_hit = dst.keyword_hit or src.keyword_hit
