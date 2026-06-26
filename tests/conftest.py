"""pytest 全局配置:为所有测试设置必填环境变量,避免污染真实环境。"""
import os

os.environ.setdefault("SEEKDB_PASSWORD", "test_password")
os.environ.setdefault("API_KEY", "test_api_key")
os.environ.setdefault("LLM_API_BASE", "http://fake/v1")
os.environ.setdefault("LLM_API_KEY", "fake")
os.environ.setdefault("EMBEDDING_API_BASE", "http://fake/v1")
os.environ.setdefault("EMBEDDING_API_KEY", "fake")
