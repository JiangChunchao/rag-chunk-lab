"""Text chunking strategies for retrieval-augmented generation (RAG) experiments.

Chunking is the step that turns a long document into the pieces a retriever
can actually find. Chunk size and overlap directly affect recall: chunks that
are too large dilute the embedding, chunks that are too small lose context.

This module implements three dependency-free strategies so you can compare
them on your own documents before wiring up an embedding model:

- ``fixed_size_chunk``: sliding window over characters.
- ``sentence_chunk``: pack whole sentences up to a character budget.
- ``recursive_chunk``: split on a hierarchy of separators (paragraph ->
  line -> sentence -> clause -> character), then merge small pieces.

Every chunk carries its ``start``/``end`` character offsets in the source
text, which makes it easy to map a retrieved chunk back to its citation.
"""

from __future__ import annotations

from dataclasses import dataclass

_SENTENCE_ENDERS = "。！？!?"
DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", ";", "，", ",", " ", ""]


@dataclass(frozen=True)
class Chunk:
    """One piece of a chunked document."""

    index: int
    text: str
    start: int
    end: int

    @property
    def char_count(self) -> int:
        return len(self.text)


def _make_chunk(index: int, raw: str, start: int) -> Chunk | None:
    """Build a chunk from a raw slice, trimming surrounding whitespace."""
    stripped = raw.strip()
    if not stripped:
        return None
    lead = len(raw) - len(raw.lstrip())
    return Chunk(index=index, text=stripped, start=start + lead, end=start + lead + len(stripped))


def fixed_size_chunk(text: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Split ``text`` into fixed-size character windows with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    if not text.strip():
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        chunk = _make_chunk(len(chunks), text[start : start + chunk_size], start)
        if chunk is not None:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break  # last window already reaches the end; avoid a sliver chunk
        start += step
    return chunks


def _split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Return ``(sentence, start, end)`` spans, keeping end punctuation."""
    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        is_ender = ch in _SENTENCE_ENDERS or (
            ch == "." and (i + 1 == n or text[i + 1] in " \n")
        )
        if is_ender:
            end = i + 1
            while end < n and text[end] in _SENTENCE_ENDERS:
                end += 1
            spans.append((start, end))
            start = end
            i = end
        elif ch == "\n":
            end = i + 1
            while end < n and text[end] == "\n":
                end += 1
            if text[start:i].strip():
                spans.append((start, i))
            start = end
            i = end
        else:
            i += 1
    if start < n and text[start:].strip():
        spans.append((start, n))

    sentences: list[tuple[str, int, int]] = []
    for s, e in spans:
        seg = text[s:e]
        stripped = seg.strip()
        if not stripped:
            continue
        lead = len(seg) - len(seg.lstrip())
        sentences.append((stripped, s + lead, s + lead + len(stripped)))
    return sentences


def sentence_chunk(
    text: str, max_chars: int = 500, overlap_sentences: int = 0
) -> list[Chunk]:
    """Pack whole sentences into chunks of at most ``max_chars`` characters.

    A single sentence longer than ``max_chars`` is hard-split with
    :func:`fixed_size_chunk` so no chunk ever exceeds the budget.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    sentences = _split_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    i = 0
    while i < len(sentences):
        j = i
        while j < len(sentences) and sentences[j][2] - sentences[i][1] <= max_chars:
            j += 1
        if j == i:
            sent_text, sent_start, _ = sentences[i]
            for sub in fixed_size_chunk(sent_text, chunk_size=max_chars, overlap=0):
                chunks.append(
                    Chunk(
                        index=len(chunks),
                        text=sub.text,
                        start=sent_start + sub.start,
                        end=sent_start + sub.end,
                    )
                )
            i += 1
            continue
        chunk = _make_chunk(
            len(chunks), text[sentences[i][1] : sentences[j - 1][2]], sentences[i][1]
        )
        if chunk is not None:
            chunks.append(chunk)
        if j >= len(sentences):
            break
        i = max(j - overlap_sentences, i + 1)
    return chunks


def _split_with_offsets(text: str, separator: str, base: int) -> list[tuple[str, int]]:
    """Split ``text`` on ``separator``, keeping it attached to the left piece."""
    pieces: list[tuple[str, int]] = []
    idx = 0
    while idx < len(text):
        pos = text.find(separator, idx)
        if pos == -1:
            pieces.append((text[idx:], base + idx))
            break
        end = pos + len(separator)
        pieces.append((text[idx:end], base + idx))
        idx = end
    return [(p, s) for p, s in pieces if p]


def _recursive_pieces(
    text: str, base: int, separators: list[str], max_chars: int
) -> list[tuple[str, int]]:
    if len(text) <= max_chars:
        return [(text, base)]
    if not separators:
        return [
            (text[i : i + max_chars], base + i)
            for i in range(0, len(text), max_chars)
        ]
    separator, rest = separators[0], separators[1:]
    if separator == "":
        return [
            (text[i : i + max_chars], base + i)
            for i in range(0, len(text), max_chars)
        ]
    if separator not in text:
        return _recursive_pieces(text, base, rest, max_chars)
    pieces: list[tuple[str, int]] = []
    for piece, piece_start in _split_with_offsets(text, separator, base):
        pieces.extend(_recursive_pieces(piece, piece_start, rest, max_chars))
    return pieces


def recursive_chunk(
    text: str, max_chars: int = 500, separators: list[str] | None = None
) -> list[Chunk]:
    """Split on a separator hierarchy, then merge pieces up to ``max_chars``.

    This mirrors the recursive character splitting used by popular RAG
    frameworks: try paragraph breaks first, then lines, then sentence
    punctuation, and only fall back to raw characters when nothing else works.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not text.strip():
        return []
    seps = list(separators) if separators is not None else list(DEFAULT_SEPARATORS)
    pieces = _recursive_pieces(text, 0, seps, max_chars)

    chunks: list[Chunk] = []
    current: list[tuple[str, int]] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        raw = "".join(p for p, _ in current)
        chunk = _make_chunk(len(chunks), raw, current[0][1])
        if chunk is not None:
            chunks.append(chunk)
        current = []
        current_len = 0

    for piece, piece_start in pieces:
        if current and current_len + len(piece) > max_chars:
            flush()
        current.append((piece, piece_start))
        current_len += len(piece)
    flush()
    return chunks
