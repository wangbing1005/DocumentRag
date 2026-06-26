"""导入 data/**/*.jsonl 到 seekdb 的 ywb 表。

策略:
- 字段映射:recid|wjjdh→wjjdh、ztma→ztm、content→content+raw_text、cwsja→cwsj、
            zrza→zrz、wha→wh、rm→rm
- 正文清洗:折叠连续空行
- 向量字段:本期 Embedding API 留空,vector 写 NULL(列允许 NULL),
            待 Embedding 配好后用 scripts/ingest_vectors.py 补
- UPSERT 入库(按 wjjdh 主键幂等,可重复跑)
- 宽容策略:坏数据跳过+记日志,最后输出 imported/skipped/errors 三项计数

用法:py scripts/ingest_data.py
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import sys
from typing import Dict, Optional

# 让 import app.* 能找到包(脚本在 scripts/ 子目录)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import load_config, reset_config_cache
from app.db import connect

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ingest")

DATA_DIR = "data"

# 与 docs/schema.sql 的 ywb 字段一致
COLUMNS = ["wjjdh", "ztm", "content", "raw_text", "cwsj", "zrz", "wh", "rm"]


def clean_text(s: Optional[str]) -> str:
    """清洗正文:折叠连续空行,strip 两端空白。"""
    if not s:
        return ""
    s = re.sub(r"\n\s*\n+", "\n", s)        # 多空行折叠
    return "\n".join(line.strip() for line in s.splitlines() if line.strip()).strip()


def map_record(raw: Dict) -> Optional[Dict]:
    """jsonl 单条 → ywb 行字典。返回 None 表示该条应跳过。"""
    if not isinstance(raw, dict):
        return None
    doc_id = (raw.get("wjjdh") or raw.get("recid") or "").strip()
    content = clean_text(raw.get("content"))
    if not doc_id or not content:
        return None  # 必填项缺失,跳过
    return {
        "wjjdh":   doc_id,
        "ztm":    (raw.get("ztma") or "").strip(),
        "content": content,
        "raw_text": content,                # 全文索引列与正文同源
        "cwsj":   (raw.get("cwsja") or "").strip(),
        "zrz":    (raw.get("zrza") or "").strip(),
        "wh":     (raw.get("wha") or "").strip(),
        "rm":     (raw.get("rm") or "").strip(),
    }


def iter_records(data_dir: str):
    """遍历 data 目录下所有 jsonl,逐条 yield (file, lineno, raw)。坏行跳过。"""
    for fp in sorted(glob.glob(os.path.join(data_dir, "**", "*.jsonl"), recursive=True)):
        with open(fp, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield fp, lineno, json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning("跳过(JSON 损坏) %s:%d → %s", fp, lineno, e)


def build_upsert_sql(table: str) -> str:
    """按主键 wjjdh UPSERT(可重复执行)。vector 暂留 NULL。"""
    cols_sql = ", ".join(COLUMNS)
    placeholders = ", ".join(["%s"] * len(COLUMNS))
    updates = ", ".join(f"{c}=VALUES({c})" for c in COLUMNS if c != "wjjdh")
    return (
        f"INSERT INTO {table} ({cols_sql}) "
        f"VALUES ({placeholders}) "
        f"ON DUPLICATE KEY UPDATE {updates}"
    )


def main() -> int:
    reset_config_cache()
    cfg = load_config(require_models=False, require_api_key=False)

    logger.info("数据库:%s.%s @ %s:%s",
                cfg.seekdb.database, cfg.seekdb.table,
                cfg.seekdb.host, cfg.seekdb.port)

    sql = build_upsert_sql(cfg.seekdb.table)
    imported = skipped = errors = 0

    conn = connect(cfg.seekdb)
    try:
        with conn.cursor() as cur:
            for fp, lineno, raw in iter_records(DATA_DIR):
                row = map_record(raw)
                if row is None:
                    skipped += 1
                    logger.warning("跳过(必填缺失) %s:%d", fp, lineno)
                    continue
                try:
                    cur.execute(sql, [row[c] for c in COLUMNS])
                    imported += 1
                except Exception as e:
                    errors += 1
                    logger.error("写入失败 %s:%d wjjdh=%s → %s",
                                 fp, lineno, row["wjjdh"], e)
        conn.commit()
    finally:
        conn.close()

    logger.info("=" * 60)
    logger.info("导入完成  imported=%d  skipped=%d  errors=%d",
                imported, skipped, errors)
    logger.info("⚠️ vector 字段全为 NULL,待 Embedding API 配置后,"
                "运行 scripts/ingest_vectors.py 补向量。")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
