"""深度检索测试:线索解析、关联度、剪枝去重、收敛判定、流式轮次。"""
from app.config import load_config
from app.models import ArchiveDocument, Clue, SearchPlan
from app.services.search import depth as D


def test_parse_clues():
    cs = D.parse_clues('[{"type":"person","value":"扈万泰"},{"type":"pending","value":"渝府人3号"},{"bad":1}]')
    assert [(c.type, c.value) for c in cs] == [("person", "扈万泰"), ("pending", "渝府人3号")]
    assert D.parse_clues("not json") == []
    assert D.parse_clues("") == []


def test_parse_clues_bad_type_defaults_event():
    cs = D.parse_clues('[{"type":"xxx","value":"某事"}]')
    assert cs[0].type == "event"


def test_relevance_score():
    assert D.relevance_score("扈万泰", "扈万泰任免", ["扈万泰"]) == 1.0
    assert D.relevance_score("天气预报", "扈万泰任免参事", ["扈万泰"]) < 0.3
    assert D.relevance_score("", "q", []) == 0.0


def test_filter_clues_prune_and_dedup():
    clues = [Clue("person", "扈万泰"), Clue("event", "天气预报"), Clue("person", "扈万泰")]
    kept = D.filter_clues(clues, "扈万泰任免参事", ["扈万泰"], 0.3, set())
    # 天气预报被剪;重复扈万泰去重
    assert [(c.type, c.value) for c in kept] == [("person", "扈万泰")]


def test_filter_clues_respects_seen():
    clues = [Clue("person", "扈万泰")]
    kept = D.filter_clues(clues, "扈万泰", ["扈万泰"], 0.3, {("person", "扈万泰")})
    assert kept == []   # 已追过的不再追


def test_analyze_continuation():
    assert D.analyze_continuation(5, 3, 8, 8)["continue"] is False   # 到上限
    assert D.analyze_continuation(0, 0, 3, 8)["continue"] is False   # 收敛
    assert D.analyze_continuation(2, 1, 3, 8)["continue"] is True    # 继续


class _FakeBreadth:
    def __init__(self, mapping):
        self.mapping = mapping   # query -> docs

    def search(self, plan, query=None, top_k=None, restrict_ids=None):
        return self.mapping.get(query, [])


class _FakeLLM:
    """无状态 mock:首轮档案(D1)含"参事"线索,其余不含,自然收敛。"""

    def generate(self, prompt, **kw):
        # prompt 内包含 D1 的内容"提到参事"时给线索;否则空
        if "提到参事" in prompt:
            return '[{"type":"event","value":"参事"}]'
        return "[]"


def test_depth_stream_converges():
    cfg = load_config(require_models=False, require_api_key=False)
    docs1 = [ArchiveDocument("D1", "扈万泰任免", "提到参事", "2026")]
    docs2 = [ArchiveDocument("D2", "参事名单", "含扈万泰", "2026")]
    fb = _FakeBreadth({"扈万泰任免": docs1, "参事": docs2})
    ds = D.DepthSearcher(config=cfg, breadth=fb, llm=_FakeLLM())
    plan = SearchPlan(intent="serial", keywords=["扈万泰", "参事"])
    batches = list(ds.search_stream(plan, "扈万泰任免"))
    assert batches[0].step == 1
    assert batches[0].documents[0].doc_id == "D1"
    assert batches[-1].finished is True
    # 非流式聚合(独立一次调用,无状态 mock 保证可重入)
    all_docs, trace = ds.search(plan, "扈万泰任免")
    ids = {d.doc_id for d in all_docs}
    assert "D1" in ids and "D2" in ids
    assert len(trace) >= 1


def test_depth_respects_hard_limit(monkeypatch):
    cfg = load_config(require_models=False, require_api_key=False)
    # 每轮都有新文档和新线索,验证不会超过 depth_max_steps
    counter = {"n": 0}

    class AlwaysNew:
        def search(self, plan, query=None, top_k=None, restrict_ids=None):
            counter["n"] += 1
            return [ArchiveDocument(f"D{counter['n']}", "t", "c", "d")]

    class AlwaysClue:
        def generate(self, prompt, **kw):
            import json
            return json.dumps([{"type": "event", "value": f"线索{counter['n']}扈万泰"}])

    ds = D.DepthSearcher(config=cfg, breadth=AlwaysNew(), llm=AlwaysClue())
    plan = SearchPlan(intent="serial", keywords=["扈万泰"])
    batches = list(ds.search_stream(plan, "扈万泰"))
    assert len(batches) <= cfg.search.depth_max_steps   # 不超默认步数(8)


def test_hard_limit_enforced(monkeypatch):
    """硬上限测试:depth_max_steps=5, depth_hard_limit=12,验证实际不超过5步。"""
    monkeypatch.setenv("DEPTH_MAX_STEPS", "5")
    monkeypatch.setenv("DEPTH_HARD_LIMIT", "12")
    from app.config import reset_config_cache
    reset_config_cache()
    cfg = load_config(require_models=False, require_api_key=False)
    assert cfg.search.depth_max_steps == 5
    assert cfg.search.depth_hard_limit == 12

    counter = {"n": 0}

    class AlwaysNewDocs:
        def search(self, plan, query=None, top_k=None, restrict_ids=None):
            counter["n"] += 1
            return [ArchiveDocument(f"D{counter['n']}", "title", "content", "date")]

    class AlwaysNewClues:
        def generate(self, prompt, **kw):
            import json
            return json.dumps([{"type": "event", "value": f"新线索{counter['n']}扈万泰"}])

    ds = D.DepthSearcher(config=cfg, breadth=AlwaysNewDocs(), llm=AlwaysNewClues())
    plan = SearchPlan(intent="serial", keywords=["扈万泰"])
    batches = list(ds.search_stream(plan, "扈万泰"))
    assert len(batches) <= 5, f"max_steps=5,实际{len(batches)}步"
    reset_config_cache()


def test_empty_query_returns_empty():
    """空查询:深度检索返回空结果,不崩溃。"""
    cfg = load_config(require_models=False, require_api_key=False)

    class EmptyBreadth:
        def search(self, plan, query=None, top_k=None, restrict_ids=None):
            return []  # 始终返回空

    ds = D.DepthSearcher(config=cfg, breadth=EmptyBreadth(), llm=None)
    plan = SearchPlan(intent="serial", keywords=[])
    docs, trace = ds.search(plan, "")

    assert docs == []
    # trace 至少有一条(第一轮收敛记录),不断言为空

