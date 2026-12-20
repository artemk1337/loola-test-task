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


def excerpt_tokens(text: str, limit: int) -> str:
    tokenizer = encoding()
    tokens = tokenizer.encode_ordinary(text)
    if len(tokens) <= limit:
        return text

    marker = "\n[clipped]\n"
    remaining = limit - len(tokenizer.encode_ordinary(marker))
    if remaining < 2:
        return truncate_tokens(marker, limit)
    start = remaining // 2
    end = remaining - start
    beginning = tokenizer.decode(tokens[:start], errors="ignore")
    ending = tokenizer.decode(tokens[-end:], errors="ignore")
    return beginning + marker + ending
