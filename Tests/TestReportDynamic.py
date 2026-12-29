from contextlib import redirect_stdout
import io
import unittest

from CompareMTP import load
from ReportDynamic import parse, report, sample
from ReportPaging import SAVED, app_report, read_run, task_reference
from ReportRuntimePaging import report as runtime_report


class DynamicGraphs(unittest.TestCase):
    folder = SAVED / 'paging-engine/profile'

    @classmethod
    def setUpClass(cls):
        cls.code = (cls.folder/'code.txt').read_text().splitlines()
        cls.rows = load(cls.folder/'code.json', False)

    def test_reference(self):
        with redirect_stdout(io.StringIO()):
            report(self.folder)
            app_report(SAVED/'paging-app')
            runtime_report(SAVED/'paging-runtime')
        groups = parse(self.code, self.rows)
        self.assertEqual({k: len(v) for k, v in groups.items()}, {2: 59, 3: 31, 4: 84})

    def test_control_and_boundary(self):
        bad_width = self.code[0].replace('GRAPH|2|', 'GRAPH|1|')
        for invalid in ([], self.code[:-1], self.code * 2, [bad_width] + self.code[1:]):
            with self.assertRaises(ValueError):
                parse(invalid, self.rows)
        for seconds in (0, float('nan'), float('inf')):
            rows = [dict(self.rows[0], verifySeconds=seconds)] + self.rows[1:]
            with self.assertRaises(ValueError):
                parse(self.code, rows)

    def test_invalid_graph(self):
        for index, bad in [(1, 5), (2, 79), (3, -1), (3, 0), (3, 'nan'), (5, 'inf'),
                           (22, 1618), (24, 1), (25, 1)]:
            fields = self.code[1].split('|')
            fields[index] = str(bad)
            with self.subTest(index=index, bad=bad), self.assertRaises(ValueError):
                sample('|'.join(fields))

    def test_auto_after(self):
        long = read_run(self.folder.parent/'auto-after.json', 'auto', *task_reference('code'))
        for row in long:
            self.assertGreater(row['paging']['active'], 0)
            self.assertLess(row['paging']['active'], row['paging']['graphs'])


if __name__ == '__main__':
    unittest.main()
