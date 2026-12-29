from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ReportPaging import SAVED, checked, report, task_reference
from VerifyMapping import report as mappings


class PagingCoverage(unittest.TestCase):
    folder = SAVED / 'paging-engine'

    def test_paired_runs(self):
        with redirect_stdout(io.StringIO()):
            report(self.folder)

    def test_trace_consistency(self):
        _, trace = task_reference('code')
        for mode in ['off', 'hint', 'down']:
            row = json.loads((self.folder / f'{mode}-code-1.json').read_text())[1]
            checked(row, mode, trace[1])
            for key in ('completed', 'activeRows', 'drainedUS'):
                for broken in [-1, None, True]:
                    bad = dict(row, paging={**row['paging'], key: broken})
                    with self.subTest(mode=mode, key=key, value=broken), self.assertRaises(ValueError):
                        checked(bad, mode, trace[1])
            if mode != 'off':
                altered = [batch[:] for batch in trace[1]]
                altered[0][3] = altered[0][3][:-1]
                with self.assertRaises(ValueError):
                    checked(row, mode, altered)
            with self.assertRaises(ValueError):
                checked(row, mode, trace[1][:-1])
            with self.assertRaises(ValueError):
                checked(row, 'touch', trace[1])

    def test_mapping_pairs(self):
        source = self.folder / 'pages.csv'
        rows = source.read_text().splitlines()
        with TemporaryDirectory() as work, redirect_stdout(io.StringIO()):
            mappings(source)
            changed = rows[1].rsplit(',', 1)[0] + ',1'
            for bad in [rows[:-1], rows + [rows[1]], [rows[0], changed, *rows[2:]]]:
                path = Path(work) / 'test.csv'
                path.write_text('\n'.join(bad))
                with self.assertRaises(ValueError):
                    mappings(path)


if __name__ == '__main__':
    unittest.main()
