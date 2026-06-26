"""日志配置:控制台 + 文件(按天滚动),trace_id 全链路透传。

trace_id 用 contextvars 存储,通过 logging.Filter 自动注入每条日志记录,
业务代码无需传参——在请求入口 set_trace_id 一次,该请求内所有日志自动带同一 id。
"""
from __future__ import annotations

import logging
import os
import uuid
from contextvars import ContextVar
from logging.handlers import TimedRotatingFileHandler

_configured = False

# 当前请求/任务的 trace_id(协程/线程隔离)
_trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

LOG_FORMAT = (
    "[%(levelname)s]-[%(asctime)s]-[%(trace_id)s]-"
    "[%(filename)s:%(lineno)d]-[%(threadName)s]- %(message)s"
)


class TraceIdFilter(logging.Filter):
    """把当前 contextvar 中的 trace_id 注入日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = _trace_id_var.get()
        return True


def new_trace_id() -> str:
    """生成并设置一个新的 8 位 trace_id,返回该 id。"""
    tid = uuid.uuid4().hex[:8]
    _trace_id_var.set(tid)
    return tid


def set_trace_id(trace_id: str) -> None:
    _trace_id_var.set(trace_id or "-")


def get_trace_id() -> str:
    return _trace_id_var.get()


def bind_trace_id(generator, trace_id: str):
    """包装生成器:每次迭代(每次 next)前重设 trace_id。

    FastAPI/Starlette 用线程池迭代同步生成器,每次 next() 都在独立的
    contextvar 上下文中执行——在生成器内部只 set 一次会在下一次 next 丢失。
    本包装器在每次产出前重新绑定,确保整条链路日志 trace_id 一致。
    """
    while True:
        set_trace_id(trace_id)
        try:
            item = next(generator)
        except StopIteration:
            return
        yield item


def setup_logging(level: str = "INFO", log_dir: str = "", backup_days: int = 7) -> None:
    """配置根日志:控制台 + 按天滚动文件。重复调用幂等。

    Args:
        level: 日志级别
        log_dir: 日志目录,空则不写文件(仅控制台)
        backup_days: 滚动文件保留天数
    """
    global _configured
    if _configured:
        return

    log_level = getattr(logging, level.upper(), logging.INFO)
    trace_filter = TraceIdFilter()
    formatter = logging.Formatter(LOG_FORMAT)

    handlers: list[logging.Handler] = []

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(trace_filter)
    handlers.append(console)

    if log_dir:
        try:
            os.makedirs(log_dir, exist_ok=True)
            file_handler = TimedRotatingFileHandler(
                os.path.join(log_dir, "app.log"),
                when="midnight", interval=1, backupCount=backup_days, encoding="utf-8",
            )
            file_handler.suffix = "%Y-%m-%d"
            file_handler.setFormatter(formatter)
            file_handler.addFilter(trace_filter)
            handlers.append(file_handler)
        except Exception as e:
            print(f"无法创建日志文件,仅输出控制台: {e}")

    root = logging.getLogger()
    root.setLevel(log_level)
    for h in handlers:
        root.addHandler(h)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
