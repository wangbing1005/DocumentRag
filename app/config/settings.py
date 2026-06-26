"""集中式配置:全部从环境变量读取,启动时校验必填项。

业务代码不直接访问 os.environ,统一通过 get_config() 获取。
本地开发可用 .env 文件(不提交仓库),由 python-dotenv 加载。

第一阶段:大模型与向量化均走在线 API(Qwen 兼容 OpenAI 格式),不本地加载、不需 GPU。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

try:
    from dotenv import load_dotenv

    load_dotenv()  # 若存在 .env 则加载;不存在静默跳过
except Exception:
    pass


class ConfigError(RuntimeError):
    """配置缺失或非法时抛出。"""


def _get_str(name: str, default: Optional[str] = None, required: bool = False) -> str:
    value = os.environ.get(name, default)
    if required and (value is None or value == ""):
        raise ConfigError(f"缺少必填环境变量: {name}")
    return value if value is not None else ""


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"环境变量 {name} 必须是整数,当前值: {raw!r}")


def _get_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"环境变量 {name} 必须是数字,当前值: {raw!r}")


@dataclass(frozen=True)
class SeekdbConfig:
    host: str
    port: int
    user: str
    password: str
    database: str
    table: str


@dataclass(frozen=True)
class LLMConfig:
    """在线大模型 API(OpenAI 兼容,Qwen 9B/27B)。"""

    api_base: str       # 如 https://dashscope.aliyuncs.com/compatible-mode/v1
    api_key: str
    model: str          # 如 qwen2.5-7b-instruct / qwen-plus
    timeout: int        # 请求超时(秒)


@dataclass(frozen=True)
class EmbeddingConfig:
    """在线向量化 API。"""

    api_base: str
    api_key: str
    model: str          # 如 text-embedding-v3
    dim: int            # 1024,与 seekdb VECTOR(1024) 对齐
    timeout: int


@dataclass(frozen=True)
class APIConfig:
    host: str
    port: int
    api_key: str


@dataclass(frozen=True)
class SearchConfig:
    """检索参数。"""

    top_k: int                 # 默认返回条数
    recall_limit: int          # 每次召回上限(供重排筛选)
    depth_max_steps: int       # 深度检索默认步数(客户:>5,默认 8)
    depth_hard_limit: int      # 深度检索硬上限(防失控,12)
    depth_per_step_limit: int  # 每步新增档案上限(防爆炸)
    relevance_threshold: float # 关联性阈值:低于此判定不相关、停止继续
    synonym_dict_path: str     # 同义词/古今词表路径(可空)


@dataclass(frozen=True)
class AppConfig:
    seekdb: SeekdbConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    api: APIConfig
    search: SearchConfig
    log_level: str
    log_dir: str
    log_backup_days: int


def load_config(require_models: bool = True, require_api_key: bool = True) -> AppConfig:
    """从环境变量构建配置。

    Args:
        require_models: 是否强制要求 LLM/Embedding API 的 key(运行时需要,
            部分单元测试可设 False)。
        require_api_key: 是否强制要求服务自身的 API_KEY(起服务时为 True)。
    """
    seekdb = SeekdbConfig(
        host=_get_str("SEEKDB_HOST", default="127.0.0.1"),
        port=_get_int("SEEKDB_PORT", default=2881),
        user=_get_str("SEEKDB_USER", default="root"),
        password=_get_str("SEEKDB_PASSWORD", required=True),
        database=_get_str("SEEKDB_DATABASE", default="documentrag"),
        table=_get_str("SEEKDB_TABLE", default="ywb"),
    )
    llm = LLMConfig(
        api_base=_get_str("LLM_API_BASE", required=require_models),
        api_key=_get_str("LLM_API_KEY", required=require_models),
        model=_get_str("LLM_MODEL", default="qwen2.5-7b-instruct"),
        timeout=_get_int("LLM_TIMEOUT", default=60),
    )
    embedding = EmbeddingConfig(
        api_base=_get_str("EMBEDDING_API_BASE", required=require_models),
        api_key=_get_str("EMBEDDING_API_KEY", required=require_models),
        model=_get_str("EMBEDDING_MODEL", default="text-embedding-v3"),
        dim=_get_int("EMBEDDING_DIM", default=1024),
        timeout=_get_int("EMBEDDING_TIMEOUT", default=30),
    )
    api = APIConfig(
        host=_get_str("API_HOST", default="0.0.0.0"),
        port=_get_int("API_PORT", default=8000),
        api_key=_get_str("API_KEY", required=require_api_key),
    )
    search = SearchConfig(
        top_k=_get_int("RETRIEVE_TOP_K", default=10),
        recall_limit=_get_int("RECALL_LIMIT", default=30),
        depth_max_steps=_get_int("DEPTH_MAX_STEPS", default=8),
        depth_hard_limit=_get_int("DEPTH_HARD_LIMIT", default=12),
        depth_per_step_limit=_get_int("DEPTH_PER_STEP_LIMIT", default=20),
        relevance_threshold=_get_float("RELEVANCE_THRESHOLD", default=0.3),
        synonym_dict_path=_get_str("SYNONYM_DICT_PATH", default=""),
    )
    # 防呆:硬上限不得小于默认步数
    if search.depth_hard_limit < search.depth_max_steps:
        raise ConfigError("DEPTH_HARD_LIMIT 不能小于 DEPTH_MAX_STEPS")
    # 日志目录默认 <项目根>/logs(settings.py 在 app/config/ 下,上溯两级到项目根)
    _project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    log_dir = _get_str("LOG_DIR", default=os.path.join(_project_root, "logs"))
    return AppConfig(
        seekdb=seekdb, llm=llm, embedding=embedding,
        api=api, search=search,
        log_level=_get_str("LOG_LEVEL", default="INFO"),
        log_dir=log_dir,
        log_backup_days=_get_int("LOG_BACKUP_DAYS", default=7),
    )


_cached: Optional[AppConfig] = None


def get_config(**kwargs) -> AppConfig:
    """获取全局配置(单例缓存)。首次调用时构建并校验。"""
    global _cached
    if _cached is None:
        _cached = load_config(**kwargs)
    return _cached


def reset_config_cache() -> None:
    """清空缓存(测试用)。"""
    global _cached
    _cached = None

