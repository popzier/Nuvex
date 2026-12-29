import unittest

from TraceExpertRoutes import EXPERT_BYTES, LAYERS, parse


class RouteTests(unittest.TestCase):
    def setUp(self):
        first, remainder = divmod(EXPERT_BYTES // 256, LAYERS)
        self.sizes = [first + (i < remainder) for i in range(LAYERS)]
        self.rows = [dict(targetCalls=1, verifiedBatches=[0, 1, 0, 0])]
        self.ids = bytes(list(range(248, 256)) + list(range(255, 247, -1))).hex()
        self.lines = [f"EXPERT|{i}|{n}|{self.ids}" for i, n in enumerate(self.sizes)]

    def test_dedup_per_layer_in_order(self):
        sizes, questions = parse(self.lines, self.rows)
        self.assertEqual(sizes, self.sizes)
        batch = [list(range(248, 256))] * LAYERS
        self.assertEqual(questions, [[batch]])

    def test_bad_graph(self):
        for lines in (self.lines[:-1], self.lines + self.lines[:1], self.lines[::-1],
                      [self.lines[0][:-16]] + self.lines[1:],
                      [self.lines[0][:-2] + "ff"] + self.lines[1:],
                      [line[:-16] for line in self.lines],
                      [f"EXPERT|0|1|{self.ids}"] + self.lines[1:]):
            with self.subTest(first=lines[0]), self.assertRaises(ValueError):
                parse(lines, self.rows)


if __name__ == "__main__":
    unittest.main()
