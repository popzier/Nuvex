"""Run with python3 -B Tests/TestCompareMTP.py. No model or device required."""
from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

if __package__:
    from .CompareMTP import main
else:
    from CompareMTP import main


def samples(mode="baseline", depth=0, guesses=0, hits=0):
    def row(n):
        # One speculative batch (if any), then zero-proposal calls to the cap.
        g, h = (guesses, hits) if n > 1 else (0, 0)
        calls = max(n - 1 - h, 1)
        batches = [calls] + [0] * depth
        batches[0] -= 1
        batches[g] += 1
        return dict(mode=mode, question=f"题目{n}", input=n+1, tokens=list(range(n)),
                    draftCalls=g, targetCalls=calls, accepted=h,
                    proposedByDepth=[int(i < g) for i in range(depth)],
                    acceptedByDepth=[int(i < h) for i in range(depth)],
                    rollbacks=[int(i == g-h) for i in range(1, depth+1)],
                    verifiedBatches=batches, draftSeconds=0.01, verifySeconds=calls * 0.02,
                    decodeSeconds=(n-1) * 0.1, firstTokenSeconds=0.1, totalSeconds=1)
    return [row(n) for n in (1, 5, 6)]


class CompareMTPTests(unittest.TestCase):
    def compare(self, candidate, success=True):
        out = StringIO()
        with patch("pathlib.Path.read_text", side_effect=[json.dumps(samples()), json.dumps(candidate)]), redirect_stdout(out):
            result = main(["baseline.json", "candidate.json"])
        if success:
            self.assertEqual(0, result)
            return out.getvalue()
        self.assertNotEqual(0, result)
        self.assertEqual("", out.getvalue())
        return result

    def test_matched_ordinary_builds(self):
        data = json.dumps(samples())
        out = StringIO()
        with patch("pathlib.Path.read_text", side_effect=[data, data]), redirect_stdout(out):
            self.assertEqual(main(["--ordinary", "original.json", "optimized.json"]), 0)
        self.assertEqual(out.getvalue().count("合并输出"), 2)
        self.compare(samples(), False)

    def test_all_modes_and_depths(self):
        for mode, depth in [("mtp", 1), ("mtp2", 2), ("mtp3", 3), ("confident", 1),
                            ("adaptive", 3), ("dynamic", 3), ("lookup", 3), ("lookup", 7), ("dflash1", 1), ("dflash7", 7)]:
            with self.subTest(mode=mode, depth=depth):
                output = self.compare(samples(mode, depth, min(3, depth), min(3, depth)))
                self.assertIn("100.0%", output)
                self.assertIn(f"第 {depth} 层", output)
                self.assertIn("9 个间隔，0.9000 秒", output)

    def test_proposals_are_not_verify_calls(self):
        output = self.compare(samples("adaptive", 3, 3, 1))
        self.assertIn("草稿阶段合计 0.020000 秒", output)
        self.assertIn("20.00 ms（7 次", output)
        self.assertIn("第 2 层命中 0/2", output)
        for mode in ("adaptive", "lookup"):
            self.assertIn("无提案", self.compare(samples(mode, 3)))

    def test_legacy_timing_excludes_plain_target_calls(self):
        rows = samples("mtp", 1)
        for row in rows:
            for key in ("proposedByDepth", "acceptedByDepth", "rollbacks",
                        "verifiedBatches", "targetCalls"):
                del row[key]
            row["draftCalls"] = max(1, len(row["tokens"]) - 2)
            row["verifySeconds"] = row["draftCalls"] * 0.05
        self.assertIn("50.00 ms（7 次，旧版仅统计有提案批次）", self.compare(rows))

    def test_invalid_counts_and_statistics(self):
        for key, value in [("draftCalls", 2), ("targetCalls", 9), ("accepted", True),
                           ("proposedByDepth", [1, 0, 2]), ("acceptedByDepth", [0, 1, 0]),
                           ("verifiedBatches", [1, 2, 0, 0]), ("rollbacks", [1, 0, 0]),
                           ("rollbacks", [0, -1, 1]), ("rollbacks", [0, 1]),
                           ("verifySeconds", float("nan")), ("input", False)]:
            with self.subTest(key=key, value=value):
                candidate = samples("adaptive", 3, 3, 1)
                candidate[2][key] = value
                self.assertIn("第 3 题", self.compare(candidate, False))
        mixed = samples("lookup", 3)
        mixed[-1] = samples("lookup", 7)[-1]
        self.compare(mixed, False)

    def test_answer_or_input_mismatch_suppresses_all_metrics(self):
        for key, value in [("tokens", [0, 1, 20, 3, 4, 5]), ("tokens", [0, 1, 2, 3, 4]),
                           ("question", "另一题"), ("input", 6)]:
            with self.subTest(key=key):
                candidate = samples("confident", 1)
                candidate[2][key] = value
                self.assertIn("第 3 题", self.compare(candidate, False))


if __name__ == "__main__":
    unittest.main()
