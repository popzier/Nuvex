from pathlib import Path
import shutil
import tempfile
import unittest

from VerifyCore import SAVED, verify


class CoreTraceTests(unittest.TestCase):
    def corrupt(self, old, new):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        for prefix in ("old", "new"):
            for suffix in (".txt", ".json"):
                shutil.copy(SAVED / "core-engine" / (prefix + suffix), folder)
        path = folder / "new.txt"
        s = path.read_text()
        self.assertIn(old, s)
        path.write_text(s.replace(old, new, 1))
        return folder

    def test_changed_source_tensor(self):
        with self.assertRaisesRegex(ValueError, "两组计算图"):
            verify(self.corrupt("token_embd.weight", "other.weight"))

    def test_inconsistent_time(self):
        with self.assertRaisesRegex(ValueError, "合计"):
            verify(self.corrupt("GRAPH_TIME|0|", "GRAPH_TIME|0|1"))

    def test_missing_projections(self):
        with self.assertRaisesRegex(ValueError, "未完全覆盖"):
            verify(self.corrupt("VERIFY_PATH|1280|704|", "VERIFY_PATH|1280|703|"))


if __name__ == "__main__":
    unittest.main()
