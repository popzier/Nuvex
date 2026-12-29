"""Exercise the policy replay and the distinction between unmap and suspension."""
import unittest

from VerifyExpand import MATRIX, expected, validate


def route(start=0, width=2):
    return [bytes(range(start, start+8))*width]*40


class ExpansionTests(unittest.TestCase):
    def test_pin_and_replace(self):
        # One slot per layer. Only the first request is admitted. Both
        # projections must wait for a four-count advantage before eviction.
        a, b = route(), route(8)
        warm = expected([a, a, b, b, b], 40, 400)
        self.assertEqual((warm["packs"], warm["hits"], warm["evictions"]), (80, 80, 0))
        after = expected([a, a, b, b, b, b, b], 40, 560)
        self.assertEqual((after["packs"], after["hits"], after["evictions"]), (160, 160, 80))
        self.assertEqual(after["occupied"], 120*MATRIX)

    def test_partial_batch_and_fill_limit(self):
        self.assertEqual(expected([route(width=1)], 80, 40)["packs"], 0)
        data = expected([route(), route(width=1)], 400, 120)
        self.assertEqual((data["packs"], data["hits"]), (240, 80))
        self.assertEqual(data["occupied"], 320*MATRIX)

    def test_budget_and_position(self):
        cache = dict(bytes=120*MATRIX+212992, mib=68, threshold=2, planes=3, before=200,
                     after=100, pressureAt=128, releasedAt=129, releaseSeconds=0.003,
                     lookups=1280, batches=160, packs=80, hits=80, evictions=0,
                     occupied=120*MATRIX, resets=0)
        result = dict(mode="dynamic", cache=cache, tokens=[1]*256, targetCalls=86,
                      draftBands=24, verifiedBatches=[0, 28, 14, 44])
        validate(result, 68, 128)
        for key, value in (("releasedAt", 140), ("occupied", 72 << 20), ("releaseSeconds", float("nan")),
                           ("bytes", 69 << 20), ("batches", 6880), ("packs", 321)):
            invalid = dict(result, cache={**cache, key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(invalid, 68, 128)
        with self.assertRaises(ValueError):
            validate(result, 68, 128, mode="volatile")


if __name__ == "__main__":
    unittest.main()
