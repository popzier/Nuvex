"""Run with python3 -B TestVerifyPaging.py. No device or model required."""
import unittest

from VerifyPaging import COUNTERS, summarize, validate, validate_answer


def empty(mode=0):
    return dict(mode=mode, **dict.fromkeys(COUNTERS, 0))


def active(mode=2):
    return dict(mode=mode, graphs=2, positions=5, active=2, jobs=78, unique=1000,
                proposed=390, hits=320, issued=300, useful=240, pages=12000,
                failures=0, ready=77, faults=87, pageins=3)


WIDTHS = [0, 1, 1, 0]


class PagingTests(unittest.TestCase):
    def bad(self, record, widths=WIDTHS):
        with self.assertRaises(ValueError):
            validate(record, widths)

    def test_types_and_missing_counters(self):
        for key in ("mode", *COUNTERS):
            with self.subTest(key=key):
                row = active()
                del row[key]
                self.bad(row)
                for value in (False, 1.0, "1", None, -1):
                    self.bad({**row, key: value})
        self.bad(None)
        self.bad(active(6))
        for widths in (None, [2, 3], [0]*5, [0, True, 1, 0], [0, 1, 1., 0], [-1, 3, 0, 0]):
            self.bad(active(), widths)
        self.assertEqual(validate(dict(active(), extra=None), WIDTHS), active())

    def test_no_batches_and_disabled(self):
        for mode in range(6):
            self.assertEqual(validate(empty(mode), [0]*4), empty(mode))
        row = dict(empty(), graphs=2, positions=5, faults=71, pageins=2)
        self.assertEqual(validate(row, WIDTHS), row)
        for field in ("active", "jobs", "unique", "proposed", "hits", "issued",
                      "useful", "ready", "pages", "failures"):
            self.bad({**row, field: 1})

    def test_rank_only(self):
        row = dict(active(1), issued=0, useful=0, pages=0)
        validate(row, WIDTHS)
        for key in ("issued", "useful", "pages"):
            self.bad({**row, key: 1})
        self.bad(dict(row, hits=0, proposed=0))

    def test_hint_and_touch(self):
        for mode in (2, 3):
            row = active(mode)
            self.assertEqual(validate(row, WIDTHS), row)
            for key, bad in (("graphs", 3), ("positions", 6), ("active", 1),
                             ("failures", 1), ("jobs", 79), ("unique", 623),
                             ("unique", 1561), ("proposed", 391), ("hits", 391),
                             ("issued", 391), ("useful", 301), ("useful", 229),
                             ("pages", 299), ("ready", 79)):
                with self.subTest(mode=mode, key=key, value=bad):
                    self.bad({**row, key: bad})
            # All work may expire after a partial issue, or before ranking.
            row.update(issued=0, useful=0, pages=2, ready=1)
            validate(row, WIDTHS)
            row.update(ready=0, hits=0, proposed=0)
            self.bad(row)
            validate(dict(row, pages=0), WIDTHS)
            validate(dict(active(mode), issued=390, useful=390, hits=390), WIDTHS)

    def test_auto_bounds_by_batch_width(self):
        off = dict(empty(4), graphs=2, positions=5, faults=7, pageins=0)
        validate(off, WIDTHS)
        self.bad(dict(off, active=3))
        row = dict(active(4), active=1, jobs=39, ready=39, unique=936,
                   proposed=234, hits=200, issued=199, useful=170)
        validate(row, WIDTHS)
        # Exactly one active graph. It cannot cover more than three rows.
        self.bad(dict(row, unique=937))
        self.bad(dict(row, proposed=235))
        validate(active(4), WIDTHS)

    def test_down_uses_actual_routes(self):
        row = dict(active(5), jobs=80, unique=1600, hits=1600, proposed=1600,
                   issued=1270, useful=1270, ready=80)
        validate(row, WIDTHS)
        for key in ("proposed", "hits", "useful", "unique", "jobs"):
            self.bad({**row, key: row[key] - 1})

    def test_one_row(self):
        row = dict(active(), graphs=1, positions=1, active=1, jobs=39, unique=312,
                   proposed=78, hits=39, issued=60, useful=30, ready=30)
        validate(row, [1, 0, 0, 0])
        self.bad(dict(row, unique=313), [1, 0, 0, 0])

    def test_standalone_and_app_pooling(self):
        a = dict(paging=active(), verifiedBatches=WIDTHS)
        b = dict(usage=dict(testDraftBatches=WIDTHS, paging=dict(active(), proposed=100,
                                                                 hits=20, issued=10, useful=5)))
        self.assertEqual(validate_answer(a), active())
        self.assertEqual(validate_answer(dict(usage=dict(testDraftBatches=WIDTHS, testPaging=active()))),
                         active())
        total = summarize([a, b])
        self.assertEqual(total["mode"], 2)
        self.assertEqual(total["graphs"], 4)
        self.assertEqual(total["precision"], 340 / 490)
        self.assertEqual(total["issuedPrecision"], 245 / 310)
        self.assertEqual(total["issuedCoverage"], 245 / 2000)
        self.assertIsNone(summarize([dict(paging=empty(), verifiedBatches=[0]*4)])["readyRate"])
        for invalid in (None, {}, {"usage": None}, dict(paging=active(3), verifiedBatches=WIDTHS)):
            with self.assertRaisesRegex(ValueError, "第 2 题"):
                summarize([a, invalid])
        with self.assertRaises(ValueError):
            summarize([])


if __name__ == "__main__":
    unittest.main()
