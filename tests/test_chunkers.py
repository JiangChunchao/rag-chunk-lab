import unittest

from rag_chunk_lab import fixed_size_chunk, recursive_chunk, sentence_chunk


class TestFixedSizeChunk(unittest.TestCase):
    def test_splits_into_windows(self):
        chunks = fixed_size_chunk("a" * 1000, chunk_size=300, overlap=0)
        self.assertEqual([c.char_count for c in chunks], [300, 300, 300, 100])
        self.assertEqual([c.start for c in chunks], [0, 300, 600, 900])

    def test_overlap_steps_backwards(self):
        chunks = fixed_size_chunk("a" * 500, chunk_size=200, overlap=50)
        self.assertEqual([c.start for c in chunks], [0, 150, 300])
        self.assertEqual(chunks[-1].char_count, 200)

    def test_no_trailing_sliver_chunk(self):
        chunks = fixed_size_chunk("a" * 753, chunk_size=200, overlap=50)
        self.assertEqual(chunks[-1].end, 753)
        self.assertGreater(chunks[-1].char_count, 50)

    def test_offsets_match_source(self):
        text = "abcdefghijklmnopqrstuvwxyz" * 4
        for chunk in fixed_size_chunk(text, chunk_size=30, overlap=5):
            self.assertEqual(chunk.text, text[chunk.start : chunk.end])

    def test_empty_text(self):
        self.assertEqual(fixed_size_chunk(""), [])
        self.assertEqual(fixed_size_chunk("   \n  "), [])

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            fixed_size_chunk("abc", chunk_size=0)
        with self.assertRaises(ValueError):
            fixed_size_chunk("abc", chunk_size=10, overlap=10)


class TestSentenceChunk(unittest.TestCase):
    TEXT = "第一条是考勤规定。第二条是请假规定。第三条是加班规定。"

    def test_packs_sentences(self):
        chunks = sentence_chunk(self.TEXT, max_chars=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, self.TEXT)

    def test_respects_budget(self):
        chunks = sentence_chunk(self.TEXT, max_chars=12)
        self.assertEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(chunk.char_count, 12)

    def test_sentence_overlap_repeats_last_sentence(self):
        chunks = sentence_chunk(self.TEXT, max_chars=18, overlap_sentences=1)
        self.assertEqual(len(chunks), 2)
        self.assertIn("第二条", chunks[0].text)
        self.assertIn("第二条", chunks[1].text)

    def test_long_sentence_is_hard_split(self):
        chunks = sentence_chunk("这" * 100 + "。", max_chars=30)
        self.assertEqual([c.char_count for c in chunks], [30, 30, 30, 11])

    def test_english_sentences(self):
        text = "Chunking matters for recall. Overlap preserves context. Citations need offsets."
        chunks = sentence_chunk(text, max_chars=40)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(chunk.char_count, 40)


class TestRecursiveChunk(unittest.TestCase):
    def test_paragraphs_stay_within_budget(self):
        text = "甲" * 100 + "\n\n" + "乙" * 100
        chunks = recursive_chunk(text, max_chars=120)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(chunk.char_count, 120)

    def test_no_separator_falls_back_to_characters(self):
        chunks = recursive_chunk("x" * 250, max_chars=100)
        self.assertEqual([c.char_count for c in chunks], [100, 100, 50])

    def test_mixed_document(self):
        text = (
            "第一章 总则\n\n"
            "本制度适用于全体员工。员工应当遵守考勤纪律，按时打卡。\n\n"
            "第二章 请假\n\n"
            "请假需提前提交申请，经直属主管审批后生效；病假需提供证明。"
        )
        chunks = recursive_chunk(text, max_chars=60)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.char_count, 60)
            self.assertEqual(chunk.text, text[chunk.start : chunk.end])


if __name__ == "__main__":
    unittest.main()
