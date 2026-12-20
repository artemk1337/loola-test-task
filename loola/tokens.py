import json
from functools import lru_cache
from typing import Any

import tiktoken


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@lru_cache(maxsize=1)
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(value: Any) -> int:
    text = value if isinstance(value, str) else to_json(value)
    return len(encoding().encode_ordinary(text))


def truncate_tokens(text: str, limit: int) -> str:
    tokens = encoding().encode_ordinary(text)
    return encoding().decode(tokens[:limit], errors="ignore")
