"""Summary statistics for a set of chunks."""

from __future__ import annotations

from dataclasses import dataclass

from .chunkers import Chunk


@dataclass(frozen=True)
class ChunkStats:
    count: int
    total_chars: int
    min_chars: int
    max_chars: int
    avg_chars: float
    coverage: float  # fraction of the source text covered by at least one chunk


def _covered_chars(chunks: list[Chunk]) -> int:
    """Total source characters covered, merging overlapping intervals."""
    if not chunks:
        return 0
    intervals = sorted((c.start, c.end) for c in chunks)
    covered = 0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            covered += cur_end - cur_start
            cur_start, cur_end = start, end
    covered += cur_end - cur_start
    return covered


def summarize(chunks: list[Chunk], source_text: str | None = None) -> ChunkStats:
    """Summarize chunk sizes and (optionally) source coverage."""
    if not chunks:
        return ChunkStats(
            count=0, total_chars=0, min_chars=0, max_chars=0, avg_chars=0.0, coverage=0.0
        )
    sizes = [c.char_count for c in chunks]
    total = sum(sizes)
    coverage = 0.0
    if source_text:
        coverage = _covered_chars(chunks) / len(source_text)
    return ChunkStats(
        count=len(chunks),
        total_chars=total,
        min_chars=min(sizes),
        max_chars=max(sizes),
        avg_chars=round(total / len(sizes), 1),
        coverage=round(coverage, 4),
    )
