from statistics import median
import unittest

from VerifyMatrix import SAVED, check_operators, replay, routes


class MatrixChecks(unittest.TestCase):
    folder = SAVED / 'matrix-engine'

    def test_pairing(self):
        for rows in (2, 3, 4):
            with self.subTest(rows=rows):
                lines = (self.folder / f'code-{rows}.txt').read_text().splitlines()
                size, base, current = replay(lines, rows)
                self.assertEqual(size, rows * 24 * 40 * 8 * 2048)
                for mode, times in enumerate([base, current]):
                    raw = [float(x) for x in lines[1 + 2 * mode].split('|')[4:]]
                    for i in range(24):
                        self.assertEqual(times[i], raw[12 * ((i + mode) % 2) + i // 2])
                    self.assertAlmostEqual(median(times), float(lines[2 + 2 * mode].split()[7]), delta=.000501)

    def test_invalid_replay(self):
        lines = (self.folder / 'code-4.txt').read_text().splitlines()
        for i in range(5):
            with self.subTest(missing=i), self.assertRaises(ValueError):
                replay(lines[:i] + lines[i+1:], 4)
        for i, value in [(0, '2046'), (1, 'nan'), (3, 'inf'), (3, '-1'), (3, '0')]:
            bad = lines.copy()
            sep = '|' if i else ' '
            bad[i] = bad[i].rsplit(sep, 1)[0] + sep + value
            with self.subTest(value=value), self.assertRaises(ValueError):
                replay(bad, 4)
        for i, replacement in [(1, lines[3]), (2, lines[2].replace('median ', 'median 9')),
                               (3, lines[3].rsplit('|', 1)[0]), (4, lines[2])]:
            bad = lines.copy()
            bad[i] = replacement
            with self.subTest(line=i), self.assertRaises(ValueError):
                replay(bad, 4)

    def test_operator_coverage(self):
        checks = (self.folder / 'checks.txt').read_text().splitlines()
        self.assertEqual(check_operators(checks), 329200)
        for bad in [checks[1:], ['bad'] + checks[1:], checks[:-1] + checks[:1],
                    [checks[0].replace('76400', '100')] + checks[1:]]:
            with self.assertRaises(ValueError):
                check_operators(bad)

    def test_long_answer_routes(self):
        self.assertEqual(routes(self.folder, 'code'), ([0, 59, 31, 84], [74312, 26258, 9452, 4964]))
        self.assertEqual(routes(self.folder, 'chat'), ([1, 248, 2, 3], [79610, 41575, 492, 141]))


if __name__ == '__main__':
    unittest.main()
