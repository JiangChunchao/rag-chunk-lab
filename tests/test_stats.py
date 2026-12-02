import unittest

from rag_chunk_lab import fixed_size_chunk, recursive_chunk, summarize


class TestSummarize(unittest.TestCase):
    def test_empty(self):
        stats = summarize([])
        self.assertEqual(stats.count, 0)
        self.assertEqual(stats.coverage, 0.0)

    def test_overlap_coverage_merges_intervals(self):
        text = "a" * 100
        chunks = fixed_size_chunk(text, chunk_size=30, overlap=10)
        stats = summarize(chunks, source_text=text)
        self.assertEqual(stats.coverage, 1.0)
        self.assertEqual(stats.max_chars, 30)

    def test_recursive_coverage_is_high(self):
        text = "甲" * 100 + "\n\n" + "乙" * 100
        stats = summarize(recursive_chunk(text, max_chars=120), source_text=text)
        self.assertGreaterEqual(stats.coverage, 0.95)
        self.assertGreater(stats.avg_chars, 0)


if __name__ == "__main__":
    unittest.main()
