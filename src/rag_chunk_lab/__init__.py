"""rag-chunk-lab: dependency-free text chunking for RAG experiments."""

from .chunkers import Chunk, fixed_size_chunk, recursive_chunk, sentence_chunk
from .stats import ChunkStats, summarize

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "ChunkStats",
    "__version__",
    "fixed_size_chunk",
    "recursive_chunk",
    "sentence_chunk",
    "summarize",
]
