"""Small OpenAI-compatible chat completions client."""

import json
import time
from typing import Callable, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class ClientError(RuntimeError):
    """A terminal request or response error from the chat API."""


class ChatClient:
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60,
        attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.attempts = attempts
        self.sleep = sleep

    def complete(self, messages: list[dict], tools: Optional[list[dict]], *, max_tokens: int) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(
            self.api_base + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        for attempt in range(self.attempts):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                return self._normalize(raw)
            except HTTPError as error:
                retryable = error.code == 429 or error.code in (500, 502, 503, 504)
                if not retryable:
                    raise ClientError(f"Chat API returned HTTP {error.code}.") from None
                if attempt + 1 == self.attempts:
                    raise ClientError(f"Chat API returned HTTP {error.code} after {self.attempts} attempts.") from None
            except OSError:
                if attempt + 1 == self.attempts:
                    raise ClientError(f"Chat API network request failed after {self.attempts} attempts.") from None

            self.sleep(min(0.5 * (2 ** attempt), 2.0))
        raise ClientError("chat API request failed")

    @staticmethod
    def _normalize(raw: bytes) -> dict:
        try:
            envelope = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ClientError("chat API returned invalid JSON") from None

        try:
            choice = envelope["choices"][0]
            message = choice["message"]
            role = message["role"]
            content = message.get("content")
        except (TypeError, KeyError, IndexError, AttributeError):
            raise ClientError("chat API returned a malformed response") from None

        reason = choice.get("finish_reason")
        if reason in ("length", "content_filter"):
            raise ClientError(f"Chat API did not finish the reply ({reason}).")
        if role != "assistant" or (content is not None and not isinstance(content, str)):
            raise ClientError("chat API returned a malformed assistant message")
        result = {"role": "assistant", "content": content}
        tool_calls = message.get("tool_calls")
        if tool_calls is not None:
            if not isinstance(tool_calls, list):
                raise ClientError("chat API returned malformed tool calls")
            for call in tool_calls:
                if not isinstance(call, dict):
                    raise ClientError("chat API returned malformed tool calls")
                function = call.get("function")
                if (
                    call.get("type") != "function"
                    or not isinstance(call.get("id"), str)
                    or not isinstance(function, dict)
                    or not isinstance(function.get("name"), str)
                    or not isinstance(function.get("arguments"), str)
                ):
                    raise ClientError("chat API returned malformed tool calls")
            result["tool_calls"] = tool_calls
        if content is None and not tool_calls:
            raise ClientError("chat API returned an empty assistant message")
        return result
