import unittest

from VerifyStream import matrices, SAVED


class ReplayChecks(unittest.TestCase):
    def setUp(self):
        self.lines = (SAVED / 'stream-engine/dense.txt').read_text().splitlines()

    def test_all_graphs(self):
        self.assertEqual(len(matrices(self.lines)), 78)

    def test_measurement_integrity(self):
        index = next(i for i, s in enumerate(self.lines) if s.startswith('shape q5_K_2048x512 rows 3 ')
                     and ' mode 1 ' in s)
        for field, invalid in ((1, 'wrong'), (3, '2'), (5, '101'), (7, '0'),
                               (9, '2'), (11, '0'), (13, 'nan'), (14, '0'), (15, '-1')):
            with self.subTest(field=field), self.assertRaises(ValueError):
                copy = self.lines.copy()
                words = copy[index].split()
                words[field] = invalid
                copy[index] = ' '.join(words)
                matrices(copy)

    def test_dropped_or_duplicate(self):
        for broken in (self.lines[1:], self.lines[:-1], self.lines + self.lines[-1:],
                       [*self.lines[:-1], self.lines[-1].rsplit(' ', 1)[0]]):
            with self.assertRaises(ValueError):
                matrices(broken)


if __name__ == '__main__':
    unittest.main()
