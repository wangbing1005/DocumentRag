"""EmbeddingClient 错误处理和降级测试。"""
import math
from unittest.mock import Mock, patch

import pytest

from app.config.settings import EmbeddingConfig
from app.llm.embedding import EmbeddingClient, to_sql_vector


# ========== to_sql_vector 纯函数测试 ==========

def test_to_sql_vector_normal():
    assert to_sql_vector([0.1, 0.2, 0.3]) == "[0.1,0.2,0.3]"
    assert to_sql_vector([1.0, -1.0, 0.0]) == "[1.0,-1.0,0.0]"


def test_to_sql_vector_empty():
    assert to_sql_vector([]) == "[]"


def test_to_sql_vector_tuple():
    assert to_sql_vector((0.5, 0.6)) == "[0.5,0.6]"


def test_to_sql_vector_non_list_raises():
    with pytest.raises(TypeError, match="必须是 list/tuple"):
        to_sql_vector("not a list")
    with pytest.raises(TypeError, match="必须是 list/tuple"):
        to_sql_vector(123)
    with pytest.raises(TypeError, match="必须是 list/tuple"):
        to_sql_vector(None)


def test_to_sql_vector_nan_inf():
    # NaN/Inf 可以转为 float,但 SQL 可能不支持,这里只测格式化不报错
    result = to_sql_vector([float("nan"), float("inf"), float("-inf")])
    assert "nan" in result
    assert "inf" in result


# ========== EmbeddingClient 配置校验 ==========

def test_embedding_client_api_not_configured():
    cfg = EmbeddingConfig(api_base="", api_key="", model="test", dim=1024, timeout=30)
    client = EmbeddingClient(cfg)
    with pytest.raises(RuntimeError, match="Embedding API 未配置"):
        client.encode("test")


def test_embedding_client_api_key_missing():
    cfg = EmbeddingConfig(api_base="http://fake", api_key="", model="test", dim=1024, timeout=30)
    client = EmbeddingClient(cfg)
    with pytest.raises(RuntimeError, match="Embedding API 未配置"):
        client.encode("test")


# ========== EmbeddingClient API 调用失败 ==========

@patch("httpx.post")
def test_embedding_client_http_error(mock_post):
    mock_resp = Mock()
    mock_resp.raise_for_status.side_effect = Exception("HTTP 500")
    mock_post.return_value = mock_resp

    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=1024, timeout=30)
    client = EmbeddingClient(cfg)
    with pytest.raises(RuntimeError, match="Embedding API 调用失败"):
        client.encode("test")


@patch("httpx.post")
def test_embedding_client_invalid_json(mock_post):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.side_effect = ValueError("Invalid JSON")
    mock_post.return_value = mock_resp

    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=1024, timeout=30)
    client = EmbeddingClient(cfg)
    with pytest.raises(RuntimeError, match="Embedding API 调用失败"):
        client.encode("test")


# ========== _check_dim 维度校验 ==========

def test_check_dim_mismatch():
    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=1024, timeout=30)
    client = EmbeddingClient(cfg)
    with pytest.raises(ValueError, match="向量维度不符"):
        client._check_dim([0.1, 0.2])  # 只有 2 维,期望 1024


def test_check_dim_match():
    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=3, timeout=30)
    client = EmbeddingClient(cfg)
    vec = client._check_dim([0.1, 0.2, 0.3])
    assert vec == [0.1, 0.2, 0.3]


# ========== encode/encode_batch 集成测试 ==========

@patch("httpx.post")
def test_encode_success(mock_post):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]
    }
    mock_post.return_value = mock_resp

    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=3, timeout=30)
    client = EmbeddingClient(cfg)
    vec = client.encode("test text")
    assert vec == [0.1, 0.2, 0.3]


@patch("httpx.post")
def test_encode_batch_success(mock_post):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [
            {"index": 0, "embedding": [0.1, 0.2, 0.3]},
            {"index": 1, "embedding": [0.4, 0.5, 0.6]},
        ]
    }
    mock_post.return_value = mock_resp

    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=3, timeout=30)
    client = EmbeddingClient(cfg)
    vecs = client.encode_batch(["text1", "text2"])
    assert len(vecs) == 2
    assert vecs[0] == [0.1, 0.2, 0.3]
    assert vecs[1] == [0.4, 0.5, 0.6]


@patch("httpx.post")
def test_encode_batch_empty(mock_post):
    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=3, timeout=30)
    client = EmbeddingClient(cfg)
    vecs = client.encode_batch([])
    assert vecs == []
    mock_post.assert_not_called()


@patch("httpx.post")
def test_encode_batch_dim_mismatch_raises(mock_post):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [{"index": 0, "embedding": [0.1, 0.2]}]  # 只有 2 维
    }
    mock_post.return_value = mock_resp

    cfg = EmbeddingConfig(api_base="http://fake", api_key="key", model="test", dim=3, timeout=30)
    client = EmbeddingClient(cfg)
    with pytest.raises(ValueError, match="向量维度不符"):
        client.encode("test")

