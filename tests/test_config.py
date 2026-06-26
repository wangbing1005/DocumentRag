"""配置模块测试。"""
import pytest

from app import config as cfg


def test_defaults(monkeypatch):
    monkeypatch.setenv("SEEKDB_PASSWORD", "pw")
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.delenv("SEEKDB_HOST", raising=False)
    c = cfg.load_config(require_models=False)
    assert c.seekdb.host == "127.0.0.1"
    assert c.seekdb.port == 2881
    assert c.seekdb.table == "ywb"
    assert c.search.top_k == 10
    assert c.search.depth_max_steps == 8
    assert c.search.depth_hard_limit == 12
    assert c.embedding.dim == 1024


def test_missing_password_raises(monkeypatch):
    monkeypatch.delenv("SEEKDB_PASSWORD", raising=False)
    monkeypatch.setenv("API_KEY", "k")
    with pytest.raises(cfg.ConfigError):
        cfg.load_config(require_models=False)


def test_missing_api_key_when_required(monkeypatch):
    monkeypatch.setenv("SEEKDB_PASSWORD", "pw")
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(cfg.ConfigError):
        cfg.load_config(require_models=False, require_api_key=True)


def test_invalid_int(monkeypatch):
    monkeypatch.setenv("SEEKDB_PASSWORD", "pw")
    monkeypatch.setenv("API_KEY", "k")
    monkeypatch.setenv("SEEKDB_PORT", "not_a_number")
    with pytest.raises(cfg.ConfigError):
        cfg.load_config(require_models=False)


def test_require_models(monkeypatch):
    monkeypatch.setenv("SEEKDB_PASSWORD", "pw")
    monkeypatch.setenv("API_KEY", "k")
    # 清掉在线 API 的 key,require_models=True 应报错
    monkeypatch.delenv("LLM_API_BASE", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_API_BASE", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    with pytest.raises(cfg.ConfigError):
        cfg.load_config(require_models=True, require_api_key=False)
