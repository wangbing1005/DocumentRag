"""DocumentRag — 档案智能检索(RAG)与编研系统。

基于 seekdb 的档案 RAG:多路检索 + 重排 + 大模型,产出带出处的问答答案
与编研报告。FastAPI 开放 API 交付,配置全走环境变量。

应用入口:app.core.app_factory.create_app
"""

__version__ = "0.1.0"


def create_app(*args, **kwargs):
    """惰性导出,避免导入 app 包即触发重型依赖。"""
    from .core.app_factory import create_app as _create_app

    return _create_app(*args, **kwargs)
