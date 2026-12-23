"""模型接口。循环只依赖 complete()，所以真实模型和测试用的假模型可以互换。"""
from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # 模型给的原始 JSON 字符串，可能不合法，由工具层校验


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None

    def to_message(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        # 有些推理模型要求在工具调用期间把思考内容原样带回去
        if self.reasoning is not None:
            message["reasoning_content"] = self.reasoning
        return message


class Model(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> Reply: ...


class OpenAICompatibleModel:
    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 120, retries: int = 2, backoff: float = 1.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        return self._parse(self._post(json.dumps(body).encode("utf-8")))

    def _post(self, body: bytes) -> Any:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:500]
                failure = LLMError(f"模型服务返回 {error.code}：{detail}")
                # 密钥错误、参数错误重试也没用，只重试限流和服务端故障
                if error.code not in self.RETRY_STATUS:
                    raise failure from error
            except ValueError as error:
                raise LLMError("模型服务返回的不是合法 JSON") from error
            except (OSError, http.client.HTTPException) as error:
                failure = LLMError(f"连接模型服务失败：{error}")
            if attempt < self.retries:
                time.sleep(self.backoff * 2**attempt)
        raise failure

    @staticmethod
    def _parse(data: Any) -> Reply:
        try:
            message = data["choices"][0]["message"]
            calls = [
                ToolCall(c["id"], c["function"]["name"], c["function"].get("arguments") or "{}")
                for c in message.get("tool_calls") or []
            ]
            return Reply(message.get("content") or "", calls, message.get("reasoning_content"))
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise LLMError("模型服务返回的结构不符合预期") from error


class ScriptedModel:
    """按剧本依次回复的假模型：测试不花钱，结果可重复。"""

    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        self.requests.append(json.loads(json.dumps(messages)))
        if not self.replies:
            raise LLMError("剧本已经用完")
        return self.replies.pop(0)
