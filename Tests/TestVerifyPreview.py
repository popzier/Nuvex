import unittest

from VerifyPreview import counters


class PreviewChecks(unittest.TestCase):
    def setUp(self):
        self.usage = dict(testPreviewUpdates=99, testFaults=1400, testPageins=5,
                          output=256, totalSeconds=5.0)

    def test_valid(self):
        self.assertEqual(counters(self.usage, True), (99, 1400, 5))
        counters(dict(self.usage, testPreviewUpdates=256), False)
        counters(dict(self.usage, output=1, testPreviewUpdates=0), True)

    def test_missing_or_invalid_event_count(self):
        for key in ['testPreviewUpdates', 'testFaults', 'testPageins']:
            for value in [-1, None, True]:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    counters(dict(self.usage, **{key: value}), False)

    def test_refresh_bounds(self):
        for updates, paced in [(0, False), (257, False), (121, True)]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                counters(dict(self.usage, testPreviewUpdates=updates), paced)


if __name__ == '__main__':
    unittest.main()
