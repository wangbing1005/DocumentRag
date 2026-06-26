"""查询扩展测试:纪年换算、繁简、同义词。"""
from app.services.search.expand import cn_to_int, convert_era, QueryExpander


def test_cn_to_int():
    assert cn_to_int("元") == 1
    assert cn_to_int("十") == 10
    assert cn_to_int("十八") == 18
    assert cn_to_int("三十") == 30
    assert cn_to_int("三十八") == 38
    assert cn_to_int("") is None
    assert cn_to_int("abc") is None


def test_convert_era():
    assert convert_era("民国三十八年的档案") == ["1949"]
    assert convert_era("宣统元年") == ["1909"]
    assert convert_era("光绪元年") == ["1875"]
    assert convert_era("没有纪年") == []


def test_expander_basic():
    e = QueryExpander()
    out = e.expand("查询民国三十八年文件")
    assert "查询民国三十八年文件" in out      # 原查询保留
    assert any("1949" in v for v in out)       # 纪年换算变体
    # 去重保序
    assert len(out) == len(set(out))


def test_expander_synonym(tmp_path):
    import json
    d = tmp_path / "syn.json"
    d.write_text(json.dumps({"合同": ["协议", "契约"]}), encoding="utf-8")
    e = QueryExpander(str(d))
    out = e.expand("查采购合同", keywords=["合同"])
    assert any("协议" in v for v in out)
    assert any("契约" in v for v in out)


def test_expander_empty():
    e = QueryExpander()
    assert e.expand("") == [] or e.expand("") == [""]  # 空查询不崩
