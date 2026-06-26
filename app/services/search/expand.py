"""查询扩展:繁简转换、旧纪年→公元、同义词/古今词。

目的:求"全"——把一个查询扩成多个等价查询,扩大召回覆盖。
纯逻辑(纪年转换、词表查询)可单测;OpenCC 懒加载,缺失时降级为原样。
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional

logger = logging.getLogger("documentrag.services.search.expand")

# 中文数字 → 阿拉伯数字(用于旧纪年解析)
_CN_NUM = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

# 王朝/民国 纪年元年(公元),用于换算
_ERA_BASE = {
    "民国": 1911,    # 民国 N 年 = 1911 + N
    "宣统": 1908,    # 宣统元年 = 1909,故基数 1908 + N
    "光绪": 1874,    # 光绪元年 = 1875
    "康熙": 1661,
    "乾隆": 1735,
}


def cn_to_int(cn: str) -> Optional[int]:
    """中文数字串 → 整数,支持 '三十八''元''十''二十'。失败返回 None。纯函数。"""
    cn = cn.strip()
    if not cn:
        return None
    if cn == "元":
        return 1
    if all(c in _CN_NUM for c in cn):
        # 处理 '十'/'十八'/'三十'/'三十八'
        if "十" in cn:
            parts = cn.split("十")
            tens = _CN_NUM[parts[0]] if parts[0] else 1
            ones = _CN_NUM[parts[1]] if len(parts) > 1 and parts[1] else 0
            return tens * 10 + ones
        # 纯个位连写(如 '一九四九' 当年份)
        if len(cn) > 1:
            return int("".join(str(_CN_NUM[c]) for c in cn))
        return _CN_NUM[cn]
    return None


def convert_era(text: str) -> List[str]:
    """把文本中的旧纪年换算为公元年份字符串列表(如 '民国三十八年'→['1949'])。纯函数。"""
    out: List[str] = []
    pattern = re.compile(r"(民国|宣统|光绪|康熙|乾隆)([零〇一二两三四五六七八九十元]+)年")
    for era, num_cn in pattern.findall(text):
        n = cn_to_int(num_cn)
        if n is not None and era in _ERA_BASE:
            out.append(str(_ERA_BASE[era] + n))
    return out


class QueryExpander:
    """查询扩展器:繁简 + 纪年 + 同义词。"""

    def __init__(self, synonym_dict_path: str = ""):
        self._synonyms: Dict[str, List[str]] = {}
        self._cc = None
        self._load_synonyms(synonym_dict_path)

    def _load_synonyms(self, path: str) -> None:
        if path and os.path.isfile(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self._synonyms = json.load(f)
            except Exception as e:
                logger.warning("同义词表加载失败 %s: %s", path, e)

    def _to_simplified(self, text: str) -> Optional[str]:
        """繁→简;OpenCC 缺失或无变化返回 None。"""
        try:
            if self._cc is None:
                from opencc import OpenCC
                self._cc = OpenCC("t2s")
            simp = self._cc.convert(text)
            return simp if simp != text else None
        except Exception:
            return None

    def expand(self, query: str, keywords: Optional[List[str]] = None) -> List[str]:
        """生成等价查询列表(含原查询),去重保序。"""
        variants: List[str] = [query]

        simp = self._to_simplified(query)
        if simp:
            variants.append(simp)

        for year in convert_era(query):
            variants.append(re.sub(r"(民国|宣统|光绪|康熙|乾隆)[零〇一二两三四五六七八九十元]+年", year, query))

        for kw in (keywords or []):
            for syn in self._synonyms.get(kw, []):
                if syn and syn != kw:
                    variants.append(query.replace(kw, syn))

        seen: List[str] = []
        for v in variants:
            v = v.strip()
            if v and v not in seen:
                seen.append(v)
        return seen
