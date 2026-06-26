"""基于 AgentScope 的大模型 Chat 客户端(Model 层薄封装)。

与 app.llm.chat.LLMClient 保持同签名(generate),底层改用 AgentScope 的
DeepSeekChatModel,实现"大模型调用走 AgentScope 技术栈"且不改动业务代码。

设计要点:
- service 层在同步生成器(SSE)里多次调用 generate,故用一个常驻后台事件循环
  做同步→异步桥接:循环只建一次、永不关闭,httpx AsyncClient 始终绑在活循环上,
  避免反复 asyncio.run 导致的 "Event loop is closed"。
- run_coroutine_threadsafe 跨线程安全,适配 Starlette 线程池跨线程迭代生成器。
"""
from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, List, Optional

from ..config import LLMConfig

logger = logging.getLogger("documentrag.llm.agentscope_chat")


class _LoopBridge:
    """进程级常驻事件循环:把异步模型调用桥接到同步调用方。

    循环在后台守护线程里 run_forever,只创建一次。所有异步调用通过
    run_coroutine_threadsafe 提交,天然跨线程安全。
    """

    _loop: Optional[asyncio.AbstractEventLoop] = None
    _lock = threading.Lock()

    @classmethod
    def run(cls, coro):
        """在常驻循环上执行协程并同步返回结果。"""
        if cls._loop is None:
            with cls._lock:
                if cls._loop is None:
                    loop = asyncio.new_event_loop()
                    t = threading.Thread(
                        target=loop.run_forever,
                        name="agentscope-chat-loop",
                        daemon=True,
                    )
                    t.start()
                    cls._loop = loop
        return asyncio.run_coroutine_threadsafe(coro, cls._loop).result()


# PLACEHOLDER_CLIENT
class AgentScopeChatClient:
    """与 LLMClient 同签名的大模型客户端,底层走 AgentScope DeepSeekChatModel。"""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._model = None  # 懒加载

    @property
    def model(self):
        """懒加载 DeepSeekChatModel(每客户端一个实例,绑常驻循环)。"""
        if self._model is None:
            from agentscope.model import DeepSeekChatModel
            from agentscope.credential import DeepSeekCredential

            if not self.config.api_base or not self.config.api_key:
                raise RuntimeError("LLM API 未配置(LLM_API_BASE / LLM_API_KEY)")

            self._model = DeepSeekChatModel(
                credential=DeepSeekCredential(
                    api_key=self.config.api_key,
                    base_url=self.config.api_base,
                ),
                model=self.config.model,
                stream=False,
            )
            logger.info("AgentScope DeepSeekChatModel initialized (model=%s)", self.config.model)
        return self._model

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
        top_p: float = 0.9,
        stop_sequences: Optional[List[str]] = None,
        stream: bool = False,
    ) -> str:
        """调用大模型生成文本(同步)。失败抛出 RuntimeError,由调用方降级。

        签名与 app.llm.chat.LLMClient.generate 对齐,业务代码无需改动。
        stream 参数仅为兼容保留:本客户端服务于 service 层的非流式总结/聚类/过滤,
        传 stream=True 时退化为一次性返回完整文本。
        """
        return _LoopBridge.run(
            self._generate_async(prompt, max_tokens, temperature, top_p, stop_sequences)
        )

    async def _generate_async(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop_sequences: Optional[List[str]],
    ) -> str:
        from agentscope.message import UserMsg

        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop_sequences:
            kwargs["stop"] = stop_sequences

        try:
            resp = await self.model([UserMsg(name="user", content=prompt)], **kwargs)
            text = "".join(
                b.text for b in resp.content
                if getattr(b, "type", None) == "text"
            )
            return text.strip()
        except Exception as e:
            logger.error("AgentScope LLM 调用失败: %s", e)
            raise RuntimeError(f"AgentScope LLM 调用失败: {e}") from e

