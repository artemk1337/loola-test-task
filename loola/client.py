"""Small OpenAI-compatible chat completions client."""

import json
import math
import time
from email.utils import parsedate_to_datetime
from http.client import HTTPException, IncompleteRead
from typing import Callable, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class ClientError(RuntimeError):
    """A terminal request or response error from the chat API."""


class ContextLengthExceeded(ClientError):
    """The request exceeded the model's context limit."""


class ChatClient:
    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60,
        attempts: int = 3,
        max_retry_wait: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        if not math.isfinite(max_retry_wait) or max_retry_wait < 0:
            raise ValueError("max_retry_wait must be finite and non-negative")
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.attempts = attempts
        self.max_retry_wait = max_retry_wait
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

        remaining_wait = self.max_retry_wait
        for attempt in range(self.attempts):
            retry_after = None
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                return self._normalize(raw)
            except HTTPError as error:
                with error:
                    status = error.code
                    if status in (400, 413) and self._is_context_length_error(error):
                        raise ContextLengthExceeded("Chat API request exceeded the context length.") from None
                    if status not in (429, 500, 502, 503, 504):
                        raise ClientError(f"Chat API returned HTTP {status}.") from None
                    if attempt + 1 == self.attempts:
                        raise ClientError(f"Chat API returned HTTP {status} after {self.attempts} attempts.") from None
                    if error.headers is not None:
                        retry_after = self._retry_after(error.headers.get("Retry-After"))
            except (OSError, IncompleteRead):
                if attempt + 1 == self.attempts:
                    raise ClientError(f"Chat API network request failed after {self.attempts} attempts.") from None

            delay = max(0.5 * 2 ** min(attempt, 2), retry_after or 0.0)
            if delay > remaining_wait:
                raise ClientError("Chat API retry wait budget exceeded.")
            remaining_wait -= delay
            self.sleep(delay)
        raise ClientError("chat API request failed")

    @staticmethod
    def _is_context_length_error(error: HTTPError) -> bool:
        try:
            envelope = json.loads(error.read(8192))
        except (OSError, ValueError, HTTPException):
            return False
        details = envelope.get("error") if isinstance(envelope, dict) else None
        return isinstance(details, dict) and details.get("code") == "context_length_exceeded"

    @staticmethod
    def _retry_after(value: Optional[str]) -> Optional[float]:
        if value is None:
            return None
        try:
            delay = float(value)
            if math.isfinite(delay) and delay >= 0:
                return delay
            return None
        except (TypeError, ValueError):
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    return None
                delay = date.timestamp() - time.time()
                return max(0.0, delay) if math.isfinite(delay) else None
            except (TypeError, ValueError, OverflowError):
                return None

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
