"""给 ywb 表里 vector 为 NULL 的记录补向量。

- 入库:scripts/ingest_data.py 把文本数据入库,vector 字段留 NULL
- 补向量(本脚本):扫描 vector IS NULL 的记录 → 调 Embedding API → UPDATE
- 幂等:可反复跑,只补 NULL 的
- 批量:一次给 API 多条文本,降低调用次数与延迟
- 宽容:某条失败跳过 + 记日志,最后输出 updated/skipped/errors

用法:py scripts/ingest_vectors.py
"""
from __future__ import annotations

import logging
import os
import sys
from typing import List, Tuple

# 让 import app.* 在 scripts/ 子目录下能找到包
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import load_config, reset_config_cache
from app.db import connect
from app.llm import EmbeddingClient, to_sql_vector

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ingest_vectors")

# 单次 API 批量大小;Embedding API 一般一次最多 25 条左右,设小点保守
BATCH_SIZE = 10


def fetch_pending(conn, table: str) -> List[Tuple[str, str]]:
    """取出 vector 为 NULL 的记录,返回 [(wjjdh, content), ...]"""
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT wjjdh, content FROM {table} "
            f"WHERE vector IS NULL AND content IS NOT NULL AND content != ''"
        )
        return [(r["wjjdh"], r["content"]) for r in cur.fetchall()]


def update_vector(conn, table: str, wjjdh: str, vec_literal: str) -> None:
    """UPDATE 单条 vector;参数化防注入。"""
    with conn.cursor() as cur:
        cur.execute(
            f"UPDATE {table} SET vector = %s WHERE wjjdh = %s",
            (vec_literal, wjjdh),
        )


def main() -> int:
    reset_config_cache()
    cfg = load_config(require_models=True, require_api_key=False)
    table = cfg.seekdb.table
    logger.info("数据库:%s.%s @ %s:%s",
                cfg.seekdb.database, table,
                cfg.seekdb.host, cfg.seekdb.port)
    logger.info("Embedding 模型:%s 维度:%d",
                cfg.embedding.model, cfg.embedding.dim)

    embedder = EmbeddingClient(cfg.embedding)

    conn = connect(cfg.seekdb)
    updated = errors = 0
    try:
        pending = fetch_pending(conn, table)
        total = len(pending)
        logger.info("待补向量:%d 条", total)
        if total == 0:
            logger.info("无待补记录,直接结束。")
            return 0

        # 分批调用 API,降低延迟与失败影响
        for batch_start in range(0, total, BATCH_SIZE):
            batch = pending[batch_start: batch_start + BATCH_SIZE]
            ids = [b[0] for b in batch]
            texts = [b[1] for b in batch]
            try:
                vectors = embedder.encode_batch(texts)
            except Exception as e:
                errors += len(batch)
                logger.error("批 [%d-%d] 向量化失败,本批跳过: %s",
                             batch_start, batch_start + len(batch) - 1, e)
                continue

            # 写库:逐条 UPDATE(数据量小,批量一次提交)
            for wjjdh, vec in zip(ids, vectors):
                try:
                    update_vector(conn, table, wjjdh, to_sql_vector(vec))
                    updated += 1
                except Exception as e:
                    errors += 1
                    logger.error("写入失败 wjjdh=%s: %s", wjjdh, e)

            conn.commit()
            logger.info("进度 %d / %d  (updated=%d, errors=%d)",
                        batch_start + len(batch), total, updated, errors)
    finally:
        conn.close()

    logger.info("=" * 60)
    logger.info("补向量完成  updated=%d  errors=%d", updated, errors)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
