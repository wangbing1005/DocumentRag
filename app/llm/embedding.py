"""在线向量化客户端(OpenAI 兼容 embeddings 接口)。

第一阶段向量化走在线 API,不本地加载。输出维度与 seekdb VECTOR(dim) 对齐。
to_sql_vector 为纯函数,供检索/导入构造向量字面量。
"""
from __future__ import annotations

import logging
from typing import List

import httpx

from ..config import EmbeddingConfig

logger = logging.getLogger("documentrag.llm.embedding")


def to_sql_vector(vector: List[float]) -> str:
    """把 float 列表格式化为 seekdb 向量字面量字符串,如 '[0.1,0.2,...]'。

    纯函数,不依赖任何模型/网络,便于单测。
    """
    if not isinstance(vector, (list, tuple)):
        raise TypeError("vector 必须是 list/tuple")
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


class EmbeddingClient:
    """调用在线向量化 API(/embeddings)。"""

    def __init__(self, config: EmbeddingConfig):
        self.config = config

    def _check_dim(self, vec: List[float]) -> List[float]:
        if len(vec) != self.config.dim:
            raise ValueError(
                f"向量维度不符: 期望 {self.config.dim},实际 {len(vec)}。"
                f"请检查 EMBEDDING_MODEL 与 EMBEDDING_DIM 是否匹配"
            )
        return vec

    def _request(self, inputs: List[str]) -> List[List[float]]:
        if not self.config.api_base or not self.config.api_key:
            raise RuntimeError("Embedding API 未配置(EMBEDDING_API_BASE / EMBEDDING_API_KEY)")
        url = self.config.api_base.rstrip("/") + "/embeddings"
        payload = {"model": self.config.model, "input": inputs}
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        try:
            # trust_env=False:不读系统/环境代理,目标 API 国内直连(避免本地代理端口拦截)
            resp = httpx.post(url, json=payload, headers=headers,
                              timeout=self.config.timeout, trust_env=False)
            resp.raise_for_status()
            data = resp.json()
            # OpenAI 兼容:data.data 按 index 排序返回 embedding
            items = sorted(data["data"], key=lambda x: x.get("index", 0))
            return [[float(v) for v in it["embedding"]] for it in items]
        except Exception as e:
            logger.error("Embedding API 调用失败: %s", e)
            raise RuntimeError(f"Embedding API 调用失败: {e}") from e

    def encode(self, text: str) -> List[float]:
        """单条文本 → 向量(校验维度)。"""
        return self._check_dim(self._request([text])[0])

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """批量文本 → 向量列表(各自校验维度)。"""
        if not texts:
            return []
        return [self._check_dim(v) for v in self._request(list(texts))]


# 兼容旧引用名
EmbeddingModel = EmbeddingClient
