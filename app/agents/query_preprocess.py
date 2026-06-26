"""Query Preprocess Agent - 查询预处理Agent。

功能：
1. 基础清洗：去除特殊字符、标准化标点符号、处理空白字符
2. 纠错改写：繁简转换、纪年标准化、同义词扩展、拼写纠错
3. 查询向量化：将查询转为向量表示
4. 实体识别：提取人名、机构名、文档类型等实体

输入：原始查询字符串
输出：QueryPreprocessResult
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ..models import QueryPreprocessResult

logger = logging.getLogger("documentrag.agents.query_preprocess")


class QueryPreprocessAgent:
    """查询预处理Agent。"""

    def __init__(self, embedding_client=None, expander=None):
        """初始化。

        Args:
            embedding_client: 向量化客户端
            expander: QueryExpander实例（用于繁简转换、纪年换算）
        """
        self._embedding_client = embedding_client
        self._expander = expander
        self._synonyms = None  # 懒加载同义词配置

    @property
    def embedding_client(self):
        """懒加载embedding客户端。"""
        if self._embedding_client is None:
            from ..llm import EmbeddingClient
            from ..config import get_config
            self._embedding_client = EmbeddingClient(get_config().embedding)
        return self._embedding_client

    @property
    def expander(self):
        """懒加载QueryExpander。"""
        if self._expander is None:
            from ..services.search.expand import QueryExpander
            self._expander = QueryExpander()
        return self._expander

    @property
    def synonyms(self):
        """懒加载同义词配置。"""
        if self._synonyms is None:
            import json
            import os
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "config",
                "synonyms.json"
            )
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    self._synonyms = json.load(f)
                logger.info(f"✅ 加载同义词配置: {config_path}")
            except Exception as e:
                logger.warning(f"⚠️ 加载同义词配置失败: {e}，使用默认配置")
                self._synonyms = {"doc_types": {}, "departments": {}, "actions": {}}
        return self._synonyms

    def process(self, query: str, metadata: Optional[Dict[str, Any]] = None) -> QueryPreprocessResult:
        """预处理查询。

        Args:
            query: 原始查询
            metadata: 额外元数据

        Returns:
            QueryPreprocessResult
        """
        metadata = metadata or {}
        trace = {"original_query": query}

        # 步骤1: 基础清洗
        cleaned_query = self._basic_clean(query)
        trace["cleaned_query"] = cleaned_query

        # 步骤2: 纠错改写
        processed_query, rewrite_trace = self._rewrite(cleaned_query)
        trace.update(rewrite_trace)

        # 步骤3: 实体识别
        entities = self._extract_entities(processed_query)
        trace["entities"] = entities

        # 步骤4: 关键词提取
        keywords = self._extract_keywords(processed_query, entities)
        trace["keywords"] = keywords

        # 步骤5: 查询向量化
        vectors = self._vectorize(processed_query)
        trace["vectors_count"] = len(vectors)

        return QueryPreprocessResult(
            processed_query=processed_query,
            keywords=keywords,
            vectors=vectors,
            entities=entities,
            preprocessing_trace=trace
        )

    def _basic_clean(self, query: str) -> str:
        """基础清洗：去除特殊字符、标准化（保留语义标点）。"""
        if not query:
            return ""

        # 去除多余空白
        query = re.sub(r'\s+', ' ', query)

        # 保留语义标点（引号、书名号、顿号），去除其他特殊符号
        query = re.sub(r'[^一-龥a-zA-Z0-9，。、？！：；""''（）【】《》\s]', '', query)

        # 标准化标点符号（保留引号、书名号、顿号）
        query = query.replace('，', ' ')
        # 不要去除句号、问号、感叹号，它们可能有语义
        # query = query.replace('。', ' ').replace('？', '').replace('！', '')

        return query.strip()

    def _rewrite(self, query: str) -> Tuple[str, Dict[str, Any]]:
        """纠错改写：繁简转换、纪年标准化（支持多个纪年和时间范围）。"""
        trace = {}
        original = query

        # 繁简转换
        simplified = self.expander._to_simplified(query)
        if simplified and simplified != query:
            query = simplified
            trace["simplified"] = True
        else:
            trace["simplified"] = False

        # 纪年标准化（支持多个纪年）
        from ..services.search.expand import convert_era

        # 识别所有纪年
        era_pattern = re.compile(r"(民国|宣统|光绪|康熙|乾隆)([零〇一二两三四五六七八九十百千元]+)年")
        era_matches = era_pattern.findall(query)

        converted_years = []
        if era_matches:
            # 处理每个纪年
            for era_name, era_num in era_matches:
                era_text = f"{era_name}{era_num}年"
                years = convert_era(era_text)
                if years:
                    # 替换第一个匹配的纪年
                    query = query.replace(era_text, f"{years[0]}年", 1)
                    converted_years.append(f"{era_text} → {years[0]}年")

            trace["era_converted"] = converted_years
        else:
            trace["era_converted"] = None

        # 同义词扩展（可选，这里先记录，实际扩展在检索时做）
        trace["synonym_expansion"] = self._get_synonyms(query)

        trace["rewritten_query"] = query if query != original else None

        return query, trace

    def _get_synonyms(self, query: str) -> Dict[str, List[str]]:
        """获取同义词映射（从配置文件读取）。"""
        result = {}

        # 从配置文件中加载同义词
        synonyms_config = self.synonyms

        # 检查文档类型同义词
        for word, synonyms in synonyms_config.get("doc_types", {}).items():
            if word in query:
                result[word] = synonyms

        # 检查部门同义词
        for word, synonyms in synonyms_config.get("departments", {}).items():
            if word in query:
                result[word] = synonyms

        # 检查动作同义词
        for word, synonyms in synonyms_config.get("actions", {}).items():
            if word in query:
                result[word] = synonyms

        return result

    def _extract_entities(self, query: str) -> Dict[str, Any]:
        """实体识别：人名、机构、文档类型等（增强版）。"""
        entities = {}

        # 文档类型识别（扩展列表）
        doc_types = [
            "合同", "协议", "契约",
            "任免", "任命", "免职", "调令", "人事调动",
            "会议纪要", "会议记录", "纪要",
            "通知", "公告", "通告",
            "报告", "总结", "汇报",
            "决定", "决议", "批复",
            "函", "请示", "意见"
        ]
        for dtype in doc_types:
            if dtype in query:
                entities["doc_type"] = dtype
                break

        # 时间识别（支持年份范围）
        year_pattern = r'(\d{4})年'
        years = re.findall(year_pattern, query)
        if years:
            entities["year"] = years[0]
            if len(years) >= 2:
                entities["year_range"] = {"start": years[0], "end": years[1]}

        # 时间范围识别（近N年）
        recent_pattern = r'近([一二三四五六七八九十]+|[0-9]+)年'
        recent_match = re.search(recent_pattern, query)
        if recent_match:
            num_text = recent_match.group(1)
            # 转换中文数字
            num_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
            num = num_map.get(num_text, int(num_text) if num_text.isdigit() else 3)
            entities["recent_years"] = num

        # 部门识别（扩展）
        dept_pattern = r'(财务部|人事部|技术部|行政部|市场部|销售部|研发部|采购部|法务部|审计部|办公室)'
        depts = re.findall(dept_pattern, query)
        if depts:
            entities["department"] = depts[0]
            if len(depts) > 1:
                entities["departments"] = depts

        # 人名识别:优先用 jieba 词性标注(nr),退化到正则
        names = self._extract_person_names(query)
        if names:
            entities["person_name"] = names[0]
            if len(names) > 1:
                entities["person_names"] = names

        return entities

    def _extract_person_names(self, query: str) -> List[str]:
        """抽取人名:jieba posseg 的 nr 词性,清洗粘连动词前缀;不可用时退化到正则。"""
        from ..services.search.intent import _clean_person_name
        try:
            import jieba.posseg as pseg
            names: List[str] = []
            for w in pseg.cut(query):
                if w.flag.startswith("nr"):
                    name = _clean_person_name(w.word.strip())
                    if len(name) >= 2 and name not in names:
                        names.append(name)
            if names:
                return names
        except ImportError:
            pass
        except Exception:
            pass
        # 退化:正则(用前瞻锚点,不把锚点字吞入人名)
        name_pattern = r'[一-龥]{2,4}(?=的|任|免|调|同志|先生|女士|经理|主任|部长)'
        return re.findall(name_pattern, query)

    def _extract_keywords(self, query: str, entities: Dict[str, Any]) -> List[str]:
        """提取关键词。"""
        from ..services.search.intent import fallback_keywords

        # 使用现有的关键词提取逻辑
        keywords = fallback_keywords(query, max_kw=5)

        # 补充实体作为关键词
        if "person_name" in entities and entities["person_name"] not in keywords:
            keywords.insert(0, entities["person_name"])

        if "doc_type" in entities and entities["doc_type"] not in keywords:
            keywords.append(entities["doc_type"])

        return keywords[:5]  # 最多5个关键词

    def _vectorize(self, query: str) -> List[List[float]]:
        """查询向量化。"""
        try:
            # 调用embedding客户端（使用encode方法）
            vector = self.embedding_client.encode(query)
            return [vector] if vector else []
        except Exception as e:
            logger.warning(f"向量化失败: {e}")
            return []
