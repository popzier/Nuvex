"""Exercise the saved four-round benchmark, modifying only temporary copies."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import VerifyDraftHead as verifier

ROOT = Path(__file__).resolve().parents[1]


class DraftHeadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "fixtures"
        shutil.copytree(ROOT / "Docs/Measurements/draft-app", self.folder)

    def read(self, name):
        return json.loads((self.folder / f"{name}.json").read_text(encoding="utf-8"))

    def write(self, name, rows):
        (self.folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")

    def test_valid_four_rounds(self):
        report = verifier.verify(self.folder)
        for suite in ("code", "writing", "lang"):
            for mode in ("full", "bands"):
                self.assertIn(f"{suite}-{mode}-4.json", report)

    def test_full_projection_in_dynamic_trial(self):
        rows = self.read("writing-bands-4")
        rows[1]["usage"]["testDraftBands"] = 60
        self.write("writing-bands-4", rows)
        with self.assertRaisesRegex(ValueError, "草稿投影"):
            verifier.verify(self.folder)

    def test_token_mismatch_even_if_text_matches(self):
        rows = self.read("code-full-3")
        rows[2]["usage"]["testTokenIDs"][0] ^= 1
        self.write("code-full-3", rows)
        with self.assertRaisesRegex(ValueError, "testTokenIDs"):
            verifier.verify(self.folder)

    def test_wrong_language_projection(self):
        rows = self.read("lang-full-4")
        rows[1]["draftBands"] = 24
        self.write("lang-full-4", rows)
        with self.assertRaisesRegex(ValueError, "投影模式"):
            verifier.verify(self.folder)

    def test_skip_two_row_verification(self):
        rows = self.read("lang-bands")
        r = rows[1]
        calls = len(r["tokens"]) - 1
        # A consistent single-row histogram must still fail the MTP-specific check.
        r.update(targetCalls=calls, draftCalls=0, draftSeconds=0, accepted=0,
                 proposedByDepth=[0], acceptedByDepth=[0], rollbacks=[0], verifiedBatches=[calls, 0])
        self.write("lang-bands", rows)
        with self.assertRaisesRegex(ValueError, "双行验证"):
            verifier.verify(self.folder)

    def test_repeated_record_across_rounds(self):
        rows = self.read("code-bands-4")
        rows[0]["id"] = self.read("code-bands-1")[0]["id"]
        self.write("code-bands-4", rows)
        with self.assertRaisesRegex(ValueError, "重复"):
            verifier.verify(self.folder)

    def test_missing_last_round(self):
        for name in ("writing-full-4.json", "lang-bands-4.json"):
            with self.subTest(name=name):
                path = self.folder / name
                saved = path.read_bytes()
                path.unlink()
                try:
                    with self.assertRaisesRegex((FileNotFoundError, ValueError), name):
                        verifier.verify(self.folder)
                finally:
                    path.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
