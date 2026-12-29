"""Reject invalid speculative accounting, including an uncommitted end marker."""
import json
from pathlib import Path
import tempfile
import unittest

from VerifyAppMTP import check_depth, SAVED
from VerifyRowKernels import verify_apps


def stats(output, proposed, accepted, batches, rolled):
    return dict(output=output, mtpProposed=proposed, mtpAccepted=accepted,
                testDraftBatches=batches, testRollbacks=rolled)


class DepthTests(unittest.TestCase):
    def test_same_tokens_different_speculation(self):
        # Both trials of each binary agree, and their total proposals and
        # hits agree too. Changing the verification shapes is still a
        # different workload and must disqualify a kernel-only comparison.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for src in (SAVED / "compute-app").glob("*.json"):
                rows = json.loads(src.read_text(encoding="utf-8"))
                if src.name.startswith("rows-code-"):
                    usage = rows[1]["usage"]
                    counts = usage["testDraftBatches"]
                    counts[1] += 1
                    counts[2] -= 2
                    counts[3] += 1
                    check_depth(usage)
                (folder / src.name).write_text(json.dumps(rows), encoding="utf-8")
            (folder / "versions.txt").write_bytes((SAVED / "compute-app/versions.txt").read_bytes())
            with self.assertRaisesRegex(ValueError, "预测数或命中数不符"):
                verify_apps(folder, dynamic=True, multi=True, both=True)

    def test_stop(self):
        # EOG immediately rejected, immediately accepted, or predicted by
        # the bonus row after every candidate was accepted.
        check_depth(stats(1, 1, 0, [0, 1, 0, 0], [1, 0, 0]))
        check_depth(stats(1, 1, 1, [0, 1, 0, 0], [1, 0, 0]))
        check_depth(stats(4, 3, 3, [0, 0, 0, 1], [0, 0, 0]))
        check_depth(stats(3, 3, 2, [0, 0, 0, 1], [1, 0, 0]))

    def test_truncation(self):
        check_depth(stats(256, 253, 127, [0, 3, 125, 0], [0, 63, 0]))
        with self.assertRaises(ValueError):
            check_depth(stats(256, 253, 127, [0, 3, 125, 0], [1, 63, 0]))

    def test_impossible_rollbacks(self):
        cases = [
            stats(3, 3, 0, [0, 3, 0, 0], [0, 0, 1]),
            stats(3, 3, 2, [0, 0, 0, 1], [0, 0, 0]),
            stats(1, 1, 1, [0, 1, 0, 0], [0, 0, 0]),
            stats(1, 1, True, [0, 1, 0, 0], [1, 0, 0]),
            stats(1, 1, 1, [0, -1, 1, 0], [1, 0, 0]),
            stats(1, 1, 1, [0, 1], [1, 0, 0]),
            stats(1, 1, 1, [0, 1, 0, 0], [1, 0]),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                check_depth(case)


if __name__ == "__main__":
    unittest.main()
