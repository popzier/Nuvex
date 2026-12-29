"""Reject aggregates that miscount short or rejected speculative batches."""
import unittest
from VerifyEight import check_time, intervals, rate


class WidthTests(unittest.TestCase):
    def setUp(self):
        self.row = {"verifiedBatches": [1, 0, 0, 0, 0, 0, 0, 2],
                    "verifyByWidth": [0.04, 0, 0, 0, 0, 0, 0, 0.17],
                    "verifySeconds": 0.21}

    def test_float_accumulation(self):
        check_time(self.row)

    def test_missing_or_moved_bins(self):
        times = self.row["verifyByWidth"]
        for changed in (None, times[1:], times + [0], times[::-1][1:] + [0],
                        times[1:] + [0.04], [0] * 8, [0.01] * 8):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                check_time({**self.row, "verifyByWidth": changed})

    def test_invalid_elapsed(self):
        for bad in (0.22, 1, float('nan'), float('inf'), -0.04, True, '0.04'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_time({**self.row, "verifyByWidth": [bad] + self.row["verifyByWidth"][1:]})

    def test_visible_intervals(self):
        rows = [{"tokens": [1, 2, 3], "decodeSeconds": 0.5, "draftCalls": 7},
                {"tokens": [7, 8], "decodeSeconds": 1.5, "draftCalls": 7}]
        self.assertEqual(intervals(rows), 3)
        self.assertEqual(rate(rows), 1.5)


if __name__ == '__main__':
    unittest.main()
