"""A longer draft window must leave the three-candidate control intact."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from CompareMTP import validate_stats
from VerifyWide import SAVED, verify


class VerificationWindowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "tiles-wide"
        shutil.copytree(SAVED / self.folder.name, self.folder)

    def test_same_ids_and_totals_different_control_batches(self):
        # Both runs still agree with each other. Only an independent
        # comparison with the original three-candidate run can catch this.
        for path in self.folder.glob("code-dynamic-*.json"):
            rows = json.loads(path.read_text())
            row = rows[1]
            row["verifiedBatches"] = [0, 29, 12, 45]
            row["proposedByDepth"] = [86, 57, 45]
            validate_stats(row)
            path.write_text(json.dumps(rows))
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "相同配置"):
            verify(self.folder)

    def test_changed_warmup_token(self):
        path = self.folder / "chat-dynamic7-warm.json"
        rows = json.loads(path.read_text())
        rows[1]["tokens"][1] += 1
        path.write_text(json.dumps(rows))
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "token ID"):
            verify(self.folder)


if __name__ == "__main__":
    unittest.main()
