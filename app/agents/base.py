"""AgentScope 2.0 Agent 基类。

把各 Agent 共用的样板收口到一处：
- 懒加载 AgentScope Agent(DeepSeek model + credential)
- 调用 Agent 并解析 JSON(带指数退避重试)
- 通用 JSON 抽取

子类只需配置 agent_name / system_prompt / max_iters,即可继承上述能力，
专注于各自的业务逻辑(意图识别 / 预处理 / 检索 / 重排)。
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger("documentrag.agents.base")


class BaseAgentScopeAgent:
    """AgentScope 2.0 Agent 基类。

    子类配置方式(类属性或构造传入)：
        class FooAgent(BaseAgentScopeAgent):
            agent_name = "Foo"
            system_prompt = FOO_PROMPT
            max_iters = 1
    """

    # 子类覆盖
    agent_name: str = "Agent"
    system_prompt: str = ""
    max_iters: int = 1

    def __init__(self, agent_name: Optional[str] = None, system_prompt: Optional[str] = None):
        if agent_name is not None:
            self.agent_name = agent_name
        if system_prompt is not None:
            self.system_prompt = system_prompt
        self._agentscope_agent = None  # 懒加载

    @property
    def agentscope_agent(self):
        """懒加载 AgentScope Agent(首次调用才连接模型)。"""
        if self._agentscope_agent is None:
            from agentscope.agent import Agent, ReActConfig
            from agentscope.model import DeepSeekChatModel
            from agentscope.credential import DeepSeekCredential
            from ..config import get_config

            config = get_config()
            model = DeepSeekChatModel(
                credential=DeepSeekCredential(
                    api_key=config.llm.api_key,
                    base_url=config.llm.api_base,
                ),
                model=config.llm.model,
                stream=False,  # 结构化输出不用stream
            )
            self._agentscope_agent = Agent(
                name=self.agent_name,
                system_prompt=self.system_prompt,
                model=model,
                react_config=ReActConfig(max_iters=self.max_iters),
            )
            logger.info(
                "AgentScope Agent[%s] initialized (model=%s)",
                self.agent_name, config.llm.model,
            )
        return self._agentscope_agent

    async def _chat_json_async(self, user_content: str, max_retries: int = 3) -> Optional[Dict]:
        """调用 Agent 并解析为 JSON(异常或解析失败均重试，指数退避 1s/2s/4s)。

        Args:
            user_content: 用户消息文本
            max_retries: 最大重试次数

        Returns:
            解析后的 dict；全部失败返回 None(由调用方降级处理)
        """
        text = await self._chat_text_async(user_content, max_retries=max_retries, require_json=True)
        return self._parse_json(text) if text else None

    async def _chat_text_async(
        self, user_content: str, max_retries: int = 3, require_json: bool = False
    ) -> Optional[str]:
        """调用 Agent 返回纯文本(异常重试，指数退避 1s/2s/4s)。

        Args:
            user_content: 用户消息文本
            max_retries: 最大重试次数
            require_json: True 时要求返回内容能解析为 JSON，否则视为可重试

        Returns:
            响应文本；全部失败返回 None(由调用方降级处理)
        """
        from agentscope.message import UserMsg

        base_delay = 1.0
        for attempt in range(max_retries):
            try:
                msg = UserMsg(name="user", content=user_content)
                response_msg = await self.agentscope_agent.reply(msg)
                text = response_msg.get_text_content()
                if require_json and not self._parse_json(text):
                    raise ValueError(f"无法解析JSON: {(text or '')[:200]!r}")
                if attempt > 0:
                    logger.info("✅ AgentScope[%s]调用成功(重试%d次后)", self.agent_name, attempt)
                return text
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.warning(
                        "⚠️ AgentScope[%s]调用失败(重试%d次后仍失败): %s",
                        self.agent_name, max_retries, e,
                    )
                    return None
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    "⚠️ AgentScope[%s]调用失败(第%d/%d次)，%s秒后重试: %s",
                    self.agent_name, attempt + 1, max_retries, delay, e,
                )
                await asyncio.sleep(delay)
        return None

    @staticmethod
    def _parse_json(text: str) -> Optional[Dict]:
        """从 LLM 输出中提取 JSON。"""
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return None
