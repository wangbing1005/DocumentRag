"""广度检索测试:过滤构建、混合SQL参数对齐、归一、合并、重排、排除。"""
from app.config import load_config
from app.models import ArchiveDocument, RetrievalResult, SearchPlan
from app.services.search import breadth as B


def test_filter_clause():
    """zrz 用 LIKE(适配多人名/模糊匹配),time_range 单年用 cwsj LIKE 'YYYY%' 前缀匹配。"""
    c, p = B.build_filter_clause({"zrz": "重庆市人民政府",
                                  "time_range": {"gte": "2026", "lte": "2026"}})
    assert "zrz LIKE %s" in c
    assert "cwsj LIKE %s" in c
    assert p == ["%重庆市人民政府%", "2026%"]


def test_filter_clause_rm_multi_name():
    """rm 用 LIKE,能命中含多人名的 rm 字段(如'宋平、李长春、…')。"""
    c, p = B.build_filter_clause({"rm": "宋平"})
    assert c == "rm LIKE %s ESCAPE '\\\\'"
    assert p == ["%宋平%"]


def test_filter_clause_year_range():
    """time_range 多年范围用多个 LIKE 拼 OR。"""
    c, p = B.build_filter_clause({"time_range": {"gte": "2024", "lte": "2026"}})
    assert c.count("cwsj LIKE %s") == 3
    assert " OR " in c
    assert p == ["2024%", "2025%", "2026%"]


def test_filter_clause_year_extracts_from_text():
    """time_range 里的 '2026年' 也能解析出 4 位年份。"""
    c, p = B.build_filter_clause({"time_range": {"gte": "2026年"}})
    assert "cwsj LIKE %s" in c
    assert p == ["2026%"]


def test_filter_clause_escapes_like_wildcards():
    """用户输入含 % / _ 时被转义,不会被当作 SQL 通配符。"""
    c, p = B.build_filter_clause({"zrz": "100%处长"})
    assert p == ["%100\\%处长%"]


def test_filter_clause_rejects_unknown():
    c, p = B.build_filter_clause({"evil; DROP": "x"})
    assert c == "" and p == []


def test_filter_clause_empty():
    assert B.build_filter_clause(None) == ("", [])
    assert B.build_filter_clause({}) == ("", [])


def test_normalize():
    assert B._normalize([1.0, 3.0, 5.0]) == [0.0, 0.5, 1.0]
    assert B._normalize([0.1, 0.5, 0.9], invert=True) == [1.0, 0.5, 0.0]
    assert B._normalize([2.0, 2.0]) == [1.0, 1.0]
    assert B._normalize([]) == []


def test_merge_rows():
    rows = [
        {"wjjdh": "A", "ztm": "t", "content": "c", "cwsj": "d", "ft_score": 5.0, "vec_dist": 0.2, "kw_hit": 1},
        {"wjjdh": "B", "ztm": "t2", "content": "c2", "cwsj": "d2", "ft_score": 2.0, "vec_dist": 0.5, "kw_hit": 0},
        {"wjjdh": "", "ztm": "x"},  # 空档号跳过
    ]
    pool = B.merge_rows(rows)
    assert set(pool.keys()) == {"A", "B"}
    assert pool["A"].keyword_hit is True
    assert pool["A"].fulltext_score == 5.0
    assert pool["B"].vector_distance == 0.5


def test_rerank_order():
    pool = B.merge_rows([
        {"wjjdh": "A", "ztm": "t", "content": "c", "cwsj": "d", "ft_score": 5.0, "vec_dist": 0.1, "kw_hit": 1},
        {"wjjdh": "C", "ztm": "t3", "content": "c3", "cwsj": "d3", "ft_score": 0.0, "vec_dist": 0.9, "kw_hit": 0},
    ])
    ranked = B.rerank(pool, top_k=10)
    assert ranked[0].document.doc_id == "A"
    assert B.rerank({}, top_k=10) == []


def test_apply_exclude():
    pool = {
        "X": RetrievalResult(document=ArchiveDocument("X", "涉密通知", "涉密内容", "d")),
        "Y": RetrievalResult(document=ArchiveDocument("Y", "公开通知", "正常内容", "d")),
    }
    kept = B.apply_exclude(pool, ["涉密"])
    assert "X" not in kept and "Y" in kept
    assert B.apply_exclude(pool, []) == pool


def test_fulltext_sql_param_alignment():
    """全文路:占位符数量 == 参数数量,filter/restrict 顺序正确。"""
    cfg = load_config(require_models=False, require_api_key=False)
    s = B.BreadthSearcher(config=cfg, embedder=object())
    sql, params = s._build_fulltext_sql("扈万泰 参事", "zrz = %s", ["重庆市"], ["RSRM-1"], 30)
    assert sql.count("%s") == len(params)
    assert params[-1] == "RSRM-1"          # restrict_id 在最后
    assert "重庆市" in params               # filter 参数在内
    assert "MATCH(raw_text)" in sql
    assert "ORDER BY ft_score DESC" in sql


def test_keyword_sql_param_alignment():
    """关键词路:每个关键词 × 3 字段 LIKE,占位符与参数对齐。"""
    cfg = load_config(require_models=False, require_api_key=False)
    s = B.BreadthSearcher(config=cfg, embedder=object())
    sql, params = s._build_keyword_sql(["扈万泰", "参事"], "", [], None, 30)
    assert sql.count("%s") == len(params)
    assert "ztm LIKE" in sql and "rm LIKE" in sql and "zrz LIKE" in sql
    assert "%扈万泰%" in params
    # 无关键词时返回空 SQL
    assert s._build_keyword_sql([], "", [], None, 30) == ("", [])


def test_vector_sql_param_alignment():
    """向量路:ANN 近邻,占位符与参数对齐,带 APPROXIMATE。"""
    cfg = load_config(require_models=False, require_api_key=False)
    s = B.BreadthSearcher(config=cfg, embedder=object())
    sql, params = s._build_vector_sql("[0.1,0.2]", "zrz = %s", ["重庆市"], ["RSRM-1"], 30)
    assert sql.count("%s") == len(params)
    assert "l2_distance(vector" in sql
    assert "APPROXIMATE LIMIT" in sql
    assert params[0] == "[0.1,0.2]"        # 向量字面量在最前
    assert params[-1] == "RSRM-1"


def test_accumulate_rrf():
    """RRF:rank 越靠前贡献越大,多路命中累加。"""
    scores = {}
    B._accumulate_rrf(scores, ["A", "B", "C"], B.RRF_W_FULLTEXT)
    assert scores["A"] > scores["B"] > scores["C"]
    # 向量路再命中 A(rank1),A 累加
    a_before = scores["A"]
    B._accumulate_rrf(scores, ["A"], B.RRF_W_VECTOR)
    assert scores["A"] > a_before
    # 空 id 跳过
    B._accumulate_rrf(scores, [""], B.RRF_W_FULLTEXT)
    assert "" not in scores


def test_encode_failure_degradation():
    """向量化失败降级:embedder.encode() 抛异常 → 向量路跳过 → 全文+关键词路仍召回 → 检索仍返回结果"""
    from unittest.mock import Mock, patch

    # 创建 mock embedder,encode() 抛出 RuntimeError
    mock_embedder = Mock()
    mock_embedder.encode.side_effect = RuntimeError("向量服务不可用")

    cfg = load_config(require_models=False, require_api_key=False)
    searcher = B.BreadthSearcher(config=cfg, embedder=mock_embedder)

    # 创建测试计划
    plan = SearchPlan(keywords=["测试关键词"], rewrites=[], filters={})

    # mock logger.error 以验证向量失败被显式记录
    with patch("app.services.search.breadth.logger") as mock_logger:
        # 各路召回返回档号,回表返回完整行(统一一行 DOC001)
        with patch("app.services.search.breadth.get_connection") as mock_conn:
            mock_cursor = Mock()
            mock_cursor.fetchall.return_value = [
                {"wjjdh": "DOC001", "ztm": "测试文档", "content": "测试内容", "cwsj": "2026-05-31"}
            ]
            mock_conn.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = mock_cursor

            # 执行检索
            results = searcher.search(plan, query="测试查询")

            # 验证:(1)未崩溃;(2)返回结果(全文+关键词路);(3)向量失败被 error 记录
            assert len(results) > 0
            assert results[0].doc_id == "DOC001"
            assert mock_logger.error.called
            assert "向量化失败" in str(mock_logger.error.call_args)


def test_empty_results():
    """DB 返回空列表时不崩溃,返回空文档列表。"""
    from unittest.mock import Mock, patch
    cfg = load_config(require_models=False, require_api_key=False)

    # mock get_connection 返回空结果
    with patch("app.services.search.breadth.get_connection") as mock_conn:
        mock_cursor = Mock()
        mock_cursor.fetchall.return_value = []  # DB 返回空
        mock_conn.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = mock_cursor

        s = B.BreadthSearcher(config=cfg, embedder=object())
        plan = SearchPlan(intent="simple", keywords=["扈万泰"])
        docs = s.search(plan, query="扈万泰", top_k=10)

        assert docs == []  # 返回空列表,不崩溃
