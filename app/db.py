"""seekdb 连接助手(pymysql,MySQL 协议)。

连接参数全部来自配置(环境变量)。提供上下文管理器,确保连接关闭。
"""
from __future__ import annotations

import contextlib
import logging
from typing import Iterator

from .config import SeekdbConfig

logger = logging.getLogger("documentrag.db")


def connect(config: SeekdbConfig):
    """创建一个 pymysql 连接。"""
    import pymysql

    return pymysql.connect(
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        database=config.database,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=False,
    )


@contextlib.contextmanager
def get_connection(config: SeekdbConfig) -> Iterator["object"]:
    """连接上下文管理器:出错回滚,正常提交,最终关闭。"""
    conn = connect(config)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ping(config: SeekdbConfig) -> bool:
    """健康检查:能否连通并执行 SELECT 1。"""
    try:
        conn = connect(config)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
            return True
        finally:
            conn.close()
    except Exception as e:
        logger.warning("seekdb 连通性检查失败: %s", e)
        return False
