# Changelog

## 0.1.0 - 2026-12-02

Initial release.

- Three chunking strategies: fixed-size sliding window, sentence packing
  (Chinese and English sentence punctuation), and recursive separator
  splitting with merge.
- Every chunk carries character offsets into the source text for citations.
- Coverage statistics that merge overlapping intervals.
- CLI (`rag-chunk-lab`) with text and JSON output.
- Unit tests and a fictional Chinese policy document as a demo sample.
