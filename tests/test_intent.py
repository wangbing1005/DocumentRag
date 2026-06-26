"""意图识别测试:JSON解析、normalize、降级、关键词。"""
from app.services.search.intent import (
    parse_json, normalize_plan, fallback_plan, fallback_keywords, recognize_intent,
)


def test_parse_json():
    assert parse_json('{"a":1}') == {"a": 1}
    assert parse_json('prefix {"a":1} suffix') == {"a": 1}
    assert parse_json("no json") is None
    assert parse_json("") is None


def test_normalize_simple():
    p = normalize_plan({"intent": "simple", "keywords": ["扈万泰"]}, "查扈万泰")
    assert p.intent == "simple"
    assert "扈万泰" in p.keywords


def test_normalize_serial_keeps_without_steps():
    # serial 即使无 steps 也保留(深度检索以原查询为种子,不依赖步骤)
    p = normalize_plan({"intent": "serial"}, "先查扈万泰再筛参事")
    assert p.intent == "serial"


def test_normalize_parallel_without_steps_degrades():
    # parallel 无 steps → 退化 simple
    p = normalize_plan({"intent": "parallel"}, "技术部或行政部")
    assert p.intent == "simple"


def test_normalize_serial_with_steps():
    p = normalize_plan({
        "intent": "serial",
        "steps": [{"id": 1, "query": "扈万泰", "mode": "serial"},
                  {"id": 2, "query": "参事", "depends_on": 1}],
    }, "q")
    assert p.intent == "serial"
    assert len(p.steps) == 2
    assert p.steps[1].depends_on == 1


def test_normalize_steps_capped_at_3():
    steps = [{"id": i, "query": f"q{i}"} for i in range(1, 6)]
    p = normalize_plan({"intent": "multi", "steps": steps}, "q")
    assert len(p.steps) <= 3


def test_invalid_intent_falls_to_simple():
    p = normalize_plan({"intent": "weird"}, "查询档案")
    assert p.intent == "simple"


def test_fallback_keywords_jieba():
    kws = fallback_keywords("查2026年重庆市政府任免通知")
    assert "重庆市政府" in kws or "重庆市" in kws  # jieba 切出有意义的词
    assert "任免" in kws


def test_fallback_plan():
    p = fallback_plan("查2026年重庆市政府任免通知")
    assert p.intent == "simple"
    assert p.keywords


def test_recognize_intent_llm_none():
    # llm=None 时降级为 simple
    assert recognize_intent("查档案", None).intent == "simple"


class _FakeLLM:
    def __init__(self, out):
        self.out = out

    def generate(self, prompt, **kw):
        return self.out


def test_recognize_intent_with_llm():
    import json
    llm = _FakeLLM(json.dumps({"intent": "serial", "keywords": ["扈万泰"],
                               "steps": [{"id": 1, "query": "扈万泰"}]}))
    p = recognize_intent("先查扈万泰", llm)
    assert p.intent == "serial"


def test_recognize_intent_llm_bad_output_degrades():
    p = recognize_intent("查档案", _FakeLLM("garbage not json"))
    assert p.intent == "simple"   # 解析失败降级
