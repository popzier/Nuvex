"""Worker profiling must not hide missing projections behind grouped nodes."""
import unittest
from VerifyCore import check_groups
from VerifyTeam import check_answer


def node(op, width):
    return (op, "name", "src", "f32", str(width), "4")


class TeamChecks(unittest.TestCase):
    def setUp(self):
        self.baseline = {1: node("MUL_MAT", 8192), 3: node("SSM_CONV", 8192),
                         4: node("UNARY", 8192), 7: node("UNARY", 4), 9: node("SCALE", 4),
                         11: node("MUL_MAT_ID", 512)}
        self.groups = {3: 4, 7: 9}
        self.nodes = {i: op for i, op in self.baseline.items() if i not in (4, 9)}

    def test_grouped(self):
        check_groups(self.baseline, self.groups, self.nodes)

    def test_cross_check(self):
        row = {"question": "q", "input": 38, "tokens": [2, 4]}
        app = {"question": "q", "usage.input": 38, "usage.output": 2,
               "usage.testTokenIDs": [2, 4, 99]}
        self.assertEqual(check_answer(row, app), 2)
        for key, value in (("question", "x"), ("usage.input", 39), ("usage.output", 3),
                           ("usage.testTokenIDs", [2, 5, 99])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_answer(row, {**app, key: value})

    def test_missing_or_altered(self):
        for key in self.nodes:
            changed = self.nodes.copy()
            del changed[key]
            with self.assertRaises(ValueError):
                check_groups(self.baseline, self.groups, changed)
            changed[key] = node("MUL", 8)
            with self.assertRaises(ValueError):
                check_groups(self.baseline, self.groups, changed)

    def test_illegal_merges(self):
        for groups in ({1: 4, 7: 9}, {3: 7}, {3: 4, 7: 11}, {3: 4}, {3: 4, 7: 8}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                check_groups(self.baseline, groups, self.nodes)
        bad = self.baseline.copy()
        bad[9] = node("SCALE", 2048)
        with self.assertRaises(ValueError):
            check_groups(bad, self.groups, self.nodes)


if __name__ == "__main__":
    unittest.main()
