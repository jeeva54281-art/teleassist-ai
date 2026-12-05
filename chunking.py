"""Recursive chunking that keeps FAQ boundaries (blank-line separated) intact where possible."""
from __future__ import annotations

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # tiktoken needs a one-time download; fall back to words
    _ENC = None


def n_tokens(text: str) -> int:
    return len(_ENC.encode(text)) if _ENC else len(text.split())


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    if _ENC:
        ids = _ENC.encode(text)
        step = max(1, size - overlap)
        return [_ENC.decode(ids[i:i + size]) for i in range(0, len(ids), step) if ids[i:i + size]]
    words = text.split()
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def chunk_text(text: str, size: int = 500, overlap: int = 100) -> list[str]:
    """Pack whole FAQ entries into chunks of up to `size` tokens.

    Entries are never split unless a single entry is longer than `size`.
    The last entry of a chunk is repeated at the start of the next one when it
    fits inside `overlap`, so answers that span two entries keep their context.
    """
    entries = [e.strip() for e in text.split("\n\n") if e.strip()]
    chunks, cur = [], []
    for e in entries:
        if n_tokens(e) > size:
            if cur:
                chunks.append("\n\n".join(cur)); cur = []
            chunks.extend(_split_long(e, size, overlap))
            continue
        if cur and n_tokens("\n\n".join(cur + [e])) > size:
            chunks.append("\n\n".join(cur))
            tail = cur[-1]
            cur = [tail] if n_tokens(tail) <= overlap else []
        cur.append(e)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks
