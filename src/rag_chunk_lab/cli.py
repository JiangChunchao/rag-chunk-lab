"""Command line interface: chunk a text file and inspect the result."""

from __future__ import annotations

import argparse
import json
import sys

from .chunkers import fixed_size_chunk, recursive_chunk, sentence_chunk
from .stats import summarize

STRATEGIES = ("fixed", "sentence", "recursive")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-lab",
        description="Split a document into RAG chunks and inspect the result.",
    )
    parser.add_argument("input", help="Path to a UTF-8 text file, or '-' for stdin")
    parser.add_argument("--strategy", choices=STRATEGIES, default="recursive")
    parser.add_argument("--size", type=int, default=500, help="Max characters per chunk")
    parser.add_argument(
        "--overlap", type=int, default=50, help="Character overlap (fixed strategy)"
    )
    parser.add_argument(
        "--overlap-sentences",
        type=int,
        default=1,
        help="Sentence overlap (sentence strategy)",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _chunk(text: str, args: argparse.Namespace):
    if args.strategy == "fixed":
        return fixed_size_chunk(text, chunk_size=args.size, overlap=args.overlap)
    if args.strategy == "sentence":
        return sentence_chunk(
            text, max_chars=args.size, overlap_sentences=args.overlap_sentences
        )
    return recursive_chunk(text, max_chars=args.size)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.input == "-":
            text = sys.stdin.read()
        else:
            with open(args.input, encoding="utf-8") as fh:
                text = fh.read()
    except OSError as exc:
        print(f"error: cannot read input: {exc}", file=sys.stderr)
        return 2

    try:
        chunks = _chunk(text, args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    stats = summarize(chunks, source_text=text)
    if args.format == "json":
        payload = {
            "strategy": args.strategy,
            "stats": {
                "count": stats.count,
                "total_chars": stats.total_chars,
                "min_chars": stats.min_chars,
                "max_chars": stats.max_chars,
                "avg_chars": stats.avg_chars,
                "coverage": stats.coverage,
            },
            "chunks": [
                {
                    "index": c.index,
                    "start": c.start,
                    "end": c.end,
                    "chars": c.char_count,
                    "text": c.text,
                }
                for c in chunks
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(
        f"# strategy={args.strategy} chunks={stats.count} "
        f"avg_chars={stats.avg_chars} min={stats.min_chars} max={stats.max_chars} "
        f"coverage={stats.coverage:.1%}"
    )
    for c in chunks:
        print(f"\n--- chunk {c.index} [{c.start}:{c.end}] ({c.char_count} chars)")
        print(c.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
