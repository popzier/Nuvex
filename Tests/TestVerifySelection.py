from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from TraceVerification import report
from VerifySelection import SAVED, validate


class SelectionChecks(unittest.TestCase):
    def setUp(self):
        self.logs = [(SAVED / 'selection-engine' / name).read_text().splitlines()
                     for name in ['steps.txt', 'selection.txt', 'digests.txt', 'experts.txt']]

    def test_full_coverage(self):
        self.assertEqual(validate(*self.logs), (76, 70, 8, 21355520))

    def test_profile_coverage(self):
        source = SAVED / 'selection-engine/trace.txt'
        lines = source.read_text().splitlines()
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            report(source, 4, selection=True)
            path = Path(folder) / 'trace.txt'
            for missing in ['TEAM_PATH|0|', 'CORE_PATH|', 'GRAPH_TIME|31|', 'GRAPH_TIME|', 'VERIFY_PATH|',
                            '|CUSTOM|ffn_out-0|', '|CUSTOM|ffn_moe_out-0|', '|SET_ROWS|cache_idx_k_l3 ']:
                short = [line for line in lines if missing not in line]
                self.assertLess(len(short), len(lines))
                path.write_text('\n'.join(short))
                with self.subTest(missing=missing), self.assertRaises(ValueError):
                    report(path, 4, selection=True)

    def test_missing_clear_or_rollback(self):
        for i in [68, 74]:
            with self.subTest(step=i), self.assertRaises(ValueError):
                validate(self.logs[0][:i] + self.logs[0][i+1:], *self.logs[1:])

    def test_graph_decisions(self):
        # Cover the padded 512 -> 576 boundary, replay and reset, and
        # catch removed writes even when all the score digests still match.
        for i in [0, 1, 66, 67, 68, 72, 73]:
            for k in range(1, 11):
                graph = self.logs[1].copy()
                fields = graph[i].split('|')
                fields[k] = str(int(fields[k]) + 1)
                graph[i] = '|'.join(fields)
                with self.subTest(index=i, field=k), self.assertRaises(ValueError):
                    validate(self.logs[0], graph, *self.logs[2:])

    def test_missing_or_changed_evidence(self):
        for i in range(4):
            for replacement in [self.logs[i][1:], self.logs[i] * 2, ['invalid'] * len(self.logs[i])]:
                logs = self.logs.copy()
                logs[i] = replacement
                with self.subTest(record=i), self.assertRaises(ValueError):
                    validate(*logs)
        with self.assertRaises(ValueError):
            validate(*self.logs[:2], [self.logs[2][0], 'a' * 64], self.logs[3])


if __name__ == '__main__':
    unittest.main()
