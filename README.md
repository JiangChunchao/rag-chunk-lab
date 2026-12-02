# rag-chunk-lab

[![Tests](https://github.com/JiangChunchao/rag-chunk-lab/actions/workflows/test.yml/badge.svg)](https://github.com/JiangChunchao/rag-chunk-lab/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Dependency-free text chunking for RAG experiments. Split a document three
different ways, compare chunk sizes and coverage, and keep character offsets
for every chunk so retrieved passages can cite their source.

Chunking looks trivial until retrieval quality depends on it: chunks that
are too large dilute the embedding, chunks that are too small lose the
context an answer needs, and a chunk that cuts a policy clause in half can
make a knowledge-base answer wrong even when the model is fine. This lab
exists to make those trade-offs visible on your own documents before you
wire up an embedding model.

## Features

- **Three strategies**: fixed-size sliding window, sentence packing
  (Chinese `。！？` and English punctuation), and recursive separator
  splitting with merge (paragraph -> line -> sentence -> clause -> character).
- **Offsets on every chunk** (`start`/`end` into the source text) for
  citations and highlighting.
- **Coverage stats** that merge overlapping intervals, so overlap does not
  inflate the number.
- **CLI with text and JSON output**, plus a small Python API.
- **Zero dependencies**, Python 3.10+, 20 unit tests, CI on every push.

## Quickstart

```bash
git clone https://github.com/JiangChunchao/rag-chunk-lab.git
cd rag-chunk-lab
pip install -e .

# Chunk the bundled sample (a fictional Chinese attendance policy)
python -m rag_chunk_lab examples/policy_sample.txt --strategy recursive --size 200
```

Output (first chunks):

```text
# strategy=recursive chunks=6 avg_chars=123.8 min=34 max=191 coverage=98.7%

--- chunk 0 [0:34] (34 chars)
示例公司考勤管理制度（虚构样本，仅用于演示文本分块）

第一章 总则

--- chunk 1 [36:216] (180 chars)
第一条 为规范公司考勤管理，维护正常的工作秩序，保障员工合法权益，根据国家有关法律法规，结合公司实际情况，制定本制度。
第二条 本制度适用于公司全体正式员工、试用期员工及实习生。劳务派遣人员参照执行。
第三条 考勤管理实行打卡制，员工应在工作日上午九时前完成上班打卡，下午六时后完成下班打卡。迟到或早退三十分钟以内的，每月累计不得超过三次。
```

Note how the recursive strategy keeps whole policy articles together,
while a fixed window would cut wherever the character count lands.

## Comparing strategies

Same sample document (753 characters), `--size 200` for all three:

| Strategy   | Chunks | Avg chars | Min | Max | Coverage |
|------------|--------|-----------|-----|-----|----------|
| fixed      | 5      | 190.4     | 152 | 200 | 99.9%    |
| sentence   | 6      | 159.8     | 69  | 194 | 99.9%    |
| recursive  | 6      | 123.8     | 34  | 191 | 98.7%    |

Reading the table: `fixed` (50-char overlap) produces the most uniform
chunks but ignores sentence boundaries. `sentence` never splits a sentence
and repeats the last sentence of each chunk as overlap. `recursive`
respects document structure, at the cost of one small heading chunk
(34 chars) — in production you would merge tiny heading chunks into their
neighbours, which is on the roadmap below.

## Python API

```python
from rag_chunk_lab import recursive_chunk, summarize

text = open("examples/policy_sample.txt", encoding="utf-8").read()
chunks = recursive_chunk(text, max_chars=200)

for chunk in chunks:
    print(chunk.index, chunk.start, chunk.end, chunk.text[:30])

stats = summarize(chunks, source_text=text)
print(stats.count, stats.avg_chars, stats.coverage)
```

## CLI reference

```text
rag-chunk-lab INPUT [--strategy fixed|sentence|recursive] [--size N]
                    [--overlap N] [--overlap-sentences N]
                    [--format text|json]
```

- `INPUT` is a UTF-8 text file, or `-` to read stdin.
- `--overlap` applies to `fixed`; `--overlap-sentences` to `sentence`.
- `--format json` emits stats plus per-chunk offsets, ready to pipe into
  an embedding step.

## 中文简介

`rag-chunk-lab` 是一个零依赖的 RAG 文本分块实验工具，提供固定窗口、按句打包、递归分隔符三种分块策略，每块都带原文字符偏移，方便做引用溯源；附带覆盖率统计和命令行工具，可用仓库内的虚构考勤制度样本直接对比三种策略的效果。适合在接入向量模型之前，先在自己的文档上调分块大小与重叠。

## Roadmap

- Merge tiny heading chunks into neighbours (min-chunk-size option)
- Token-based sizing in addition to character counts
- Semantic chunking: split where embedding similarity drops
- MCP server wrapper so agents can chunk documents as a tool
- Markdown-aware splitting that keeps heading paths as chunk metadata

## Contributing

Issues and pull requests are welcome. Run the tests before submitting:

```bash
python -m unittest discover -s tests -v
```

## License

MIT, see [LICENSE](LICENSE).
