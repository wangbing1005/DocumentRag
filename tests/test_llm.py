"""LLMClient 错误处理测试:API 未配置、调用失败、格式异常、timeout。"""
import pytest
from unittest.mock import Mock, patch
import httpx

from app.llm import LLMClient
from app.config import LLMConfig


@pytest.fixture
def valid_config():
    """有效的 LLM 配置。"""
    return LLMConfig(
        api_base="http://fake-api.com/v1",
        api_key="fake-key-12345",
        model="qwen2.5-7b-instruct",
        timeout=60,
    )


@pytest.fixture
def empty_config():
    """API 未配置的 LLM 配置。"""
    return LLMConfig(
        api_base="",
        api_key="",
        model="qwen2.5-7b-instruct",
        timeout=60,
    )


def test_api_not_configured_raises_runtime_error(empty_config):
    """API 未配置时抛出 RuntimeError。"""
    client = LLMClient(empty_config)
    with pytest.raises(RuntimeError, match="LLM API 未配置"):
        client.generate("测试提示词")


def test_api_base_missing_raises_runtime_error():
    """只有 api_key 没有 api_base 时抛出 RuntimeError。"""
    config = LLMConfig(
        api_base="",
        api_key="fake-key",
        model="qwen2.5-7b-instruct",
        timeout=60,
    )
    client = LLMClient(config)
    with pytest.raises(RuntimeError, match="LLM API 未配置"):
        client.generate("测试提示词")


def test_api_key_missing_raises_runtime_error():
    """只有 api_base 没有 api_key 时抛出 RuntimeError。"""
    config = LLMConfig(
        api_base="http://fake-api.com/v1",
        api_key="",
        model="qwen2.5-7b-instruct",
        timeout=60,
    )
    client = LLMClient(config)
    with pytest.raises(RuntimeError, match="LLM API 未配置"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_http_error_raises_runtime_error(mock_post, valid_config):
    """HTTP 错误状态码时抛出 RuntimeError。"""
    mock_response = Mock()
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "500 Server Error", request=Mock(), response=Mock(status_code=500)
    )
    mock_post.return_value = mock_response

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError, match="LLM API 调用失败"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_network_error_raises_runtime_error(mock_post, valid_config):
    """网络连接失败时抛出 RuntimeError。"""
    mock_post.side_effect = httpx.ConnectError("Connection refused")

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError, match="LLM API 调用失败"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_timeout_error_raises_runtime_error(mock_post, valid_config):
    """请求超时时抛出 RuntimeError。"""
    mock_post.side_effect = httpx.TimeoutException("Request timeout")

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError, match="LLM API 调用失败"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_invalid_json_response_raises_runtime_error(mock_post, valid_config):
    """返回非法 JSON 时抛出 RuntimeError。"""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.side_effect = ValueError("Invalid JSON")
    mock_post.return_value = mock_response

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError, match="LLM API 调用失败"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_missing_choices_field_raises_runtime_error(mock_post, valid_config):
    """返回 JSON 缺少 choices 字段时抛出 RuntimeError。"""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"error": "no choices"}
    mock_post.return_value = mock_response

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError, match="LLM API 调用失败"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_missing_message_content_raises_runtime_error(mock_post, valid_config):
    """返回 JSON 缺少 message.content 字段时抛出 RuntimeError。"""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"choices": [{"message": {}}]}
    mock_post.return_value = mock_response

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError, match="LLM API 调用失败"):
        client.generate("测试提示词")


@patch("app.llm.chat.httpx.post")
def test_timeout_parameter_passed_to_httpx(mock_post, valid_config):
    """验证 timeout 参数正确传递给 httpx.post。"""
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "测试响应"}}]
    }
    mock_post.return_value = mock_response

    client = LLMClient(valid_config)
    result = client.generate("测试提示词")

    assert result == "测试响应"
    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["timeout"] == 60


@patch("app.llm.chat.httpx.post")
def test_custom_timeout_parameter(mock_post):
    """验证自定义 timeout 参数生效。"""
    config = LLMConfig(
        api_base="http://fake-api.com/v1",
        api_key="fake-key",
        model="qwen2.5-7b-instruct",
        timeout=120,
    )
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "测试响应"}}]
    }
    mock_post.return_value = mock_response

    client = LLMClient(config)
    client.generate("测试提示词")

    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["timeout"] == 120


@patch("app.llm.chat.httpx.post")
def test_error_message_clarity(mock_post, valid_config):
    """验证异常信息清晰包含原始错误。"""
    mock_post.side_effect = httpx.ConnectError("Connection to fake-api.com refused")

    client = LLMClient(valid_config)
    with pytest.raises(RuntimeError) as exc_info:
        client.generate("测试提示词")

    error_msg = str(exc_info.value)
    assert "LLM API 调用失败" in error_msg
    assert "Connection to fake-api.com refused" in error_msg

