import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from rag_chunk_lab.cli import main


class TestCli(unittest.TestCase):
    def _write_temp(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        self.addCleanup(os.unlink, path)
        return path

    def test_json_output(self):
        path = self._write_temp("第一条是考勤规定。第二条是请假规定。第三条是加班规定。")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([path, "--strategy", "sentence", "--size", "18", "--format", "json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["stats"]["count"], 2)
        self.assertEqual(payload["chunks"][0]["index"], 0)

    def test_text_output(self):
        path = self._write_temp("甲" * 100 + "\n\n" + "乙" * 100)
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([path, "--strategy", "recursive", "--size", "120"])
        self.assertEqual(code, 0)
        self.assertIn("chunk 0", buf.getvalue())

    def test_missing_file_returns_2(self):
        self.assertEqual(main(["/nonexistent/file.txt"]), 2)


if __name__ == "__main__":
    unittest.main()
