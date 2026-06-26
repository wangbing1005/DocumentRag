# -*- coding: utf-8 -*-
"""三路召回 + RRF 融合验证脚本(临时,验证完可删)。

用法:在能连 embedding API 的环境下
    python verify_recall.py 扈万泰

输出:
1. embedding 连通性(向量路能否生效)
2. 三路各自召回了哪些档号(全文 / 关键词 / 向量)
3. RRF 融合后的最终排序
"""
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from app.config import load_config, reset_config_cache
from app.db import get_connection
from app.models import SearchPlan
from app.services.search.breadth import BreadthSearcher, RRF_K


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "扈万泰"
    query = f"帮我查一下{name}的信息"

    reset_config_cache()
    cfg = load_config(require_models=True, require_api_key=False)
    s = BreadthSearcher(config=cfg)
    limit = cfg.search.recall_limit

    print(f"\n查询: {query}")
    print(f"关键词(模拟预处理切词): [{name}]")
    print("=" * 60)

    # 1. embedding 连通性
    vec_lit = s._encode_safe(name)
    if vec_lit is None:
        print("向量路: ✗ 不可用(embedding API 连不上,本环境向量路不生效)")
    else:
        print(f"向量路: ✓ 可用(查询向量已生成,维度字面量长度={len(vec_lit)})")

    # 2. 三路各自召回
    with get_connection(cfg.seekdb) as conn:
        with conn.cursor() as cur:
            ft_sql, ft_p = s._build_fulltext_sql(name, "", [], None, limit)
            cur.execute(ft_sql, ft_p)
            ft_ids = [str(r.get("wjjdh", "")) for r in cur.fetchall()]
            print(f"\n[全文路] 召回 {len(ft_ids)} 条: {ft_ids[:8]}")

            kw_sql, kw_p = s._build_keyword_sql([name], "", [], None, limit)
            cur.execute(kw_sql, kw_p)
            kw_ids = [str(r.get("wjjdh", "")) for r in cur.fetchall()]
            print(f"[关键词路] 召回 {len(kw_ids)} 条: {kw_ids[:8]}")

            if vec_lit is not None:
                vec_sql, vec_p = s._build_vector_sql(vec_lit, "", [], None, limit)
                cur.execute(vec_sql, vec_p)
                vec_ids = [str(r.get("wjjdh", "")) for r in cur.fetchall()]
                print(f"[向量路] 召回 {len(vec_ids)} 条: {vec_ids[:8]}")
            else:
                print("[向量路] 跳过(不可用)")

    # 3. 完整 search 的最终结果
    print("\n" + "=" * 60)
    plan = SearchPlan(intent="simple", keywords=[name], rewrites=[], filters={})
    docs = s.search(plan, query=query, top_k=10)
    print(f"RRF 融合后最终 {len(docs)} 条(RRF_K={RRF_K}):")
    for i, d in enumerate(docs, 1):
        print(f"  {i}. [score={d.score:.5f}] {d.doc_id} | {d.title[:45]}")


if __name__ == "__main__":
    main()
