"""Keep real graph, mode and token checks coupled to the archived runs."""
from collections import Counter
from contextlib import redirect_stdout
import io
import unittest

import ReplayHistory
import ReportGate as gate
from ReportOther import parse_graph


class GateReplay(unittest.TestCase):
    engine = gate.SAVED/'gate-engine'

    def test_reports(self):
        out = io.StringIO()
        with redirect_stdout(out):
            gate.profile(self.engine)
            gate.resident(self.engine)
            gate.signs(self.engine/'signs')
            gate.costs(self.engine)
        self.assertIn('写作归纳',out.getvalue())

    def test_complete_app(self):
        out = io.StringIO()
        with redirect_stdout(out):
            gate.app(gate.SAVED/'gate-app')
        self.assertIn('24 条正式记录与基准一致，核对 3,712 个可见词元。',out.getvalue())

    def test_per_graph_counters(self):
        samples = ['GATE|3|1|80|40|91|30','GATE|3|2|80|40|91|30',
                   'GATE|3|3|80|40|91|30','GATE|3|4|80|40|90|30']
        for w,line in enumerate(samples,1):
            self.assertEqual(gate.check_dispatch(line,3),w)
        for i,v in enumerate(['OTHER','1','5','79','0','91','31']):
            f = samples[-1].split('|')
            f[i] = v
            with self.subTest(field=i), self.assertRaises(ValueError):
                gate.check_dispatch('|'.join(f),3)
        with self.assertRaises(ValueError):
            gate.check_dispatch(samples[0],0)

    def test_trace_validation(self):
        data = (self.engine/'before/code.txt').read_text().splitlines()
        end = next(i for i,line in enumerate(data) if i and line.startswith('DYNAMIC_GRAPH|'))
        header, ops = data[0],data[1:end]
        parse_graph(header,ops)
        for rows in [ops+ops[:1], ops[1:]]:
            with self.assertRaises(ValueError):
                parse_graph(header,rows)
        for i,v in [(1,'0'),(6,'0'),(10,'99'),(11,'18'),(12,'nan'),(13,'inf'),(13,'10000000')]:
            fields = ops[0].split('|')
            fields[i]=v
            with self.subTest(field=i),self.assertRaises(ValueError):
                parse_graph(header,['|'.join(fields)]+ops[1:])

    def test_signs(self):
        data = (self.engine/'signs/code-3.txt').read_text().splitlines()
        for i,v in [(0,'TILES|gate-up|1|2'), (1,'TILES|down|0|0'), (2,'TILES|unexpected|1|1'),
                    (3,data[3].replace('mask 3','mask 7'))]:
            lines = data.copy()
            lines[i]=v
            with self.subTest(row=i),self.assertRaises(ValueError):
                gate.sign_run(lines,3)

    def test_suffix_no_lookahead(self):
        seen=ReplayHistory.Seen()
        for t in [11,22,33,44,55,11,22]:
            seen.add(t)
        self.assertEqual(seen.copy([],3,3,'suffix'),[])
        self.assertEqual(seen.copy([33],3,3,'suffix'),[44,55,11])
        self.assertEqual(seen.copy([33],3,2,'pairs'),[])
        self.assertEqual(seen.ids,[11,22,33,44,55,11,22])

    def test_draft_survey(self):
        _,suites = ReplayHistory.inputs()
        for key,n in [('code',171),('chat',229)]:
            rows,_=suites[key]
            totals=sum((ReplayHistory.replay(r,('lift','none',0)) for r in rows),Counter())
            self.assertEqual(totals['target'],n)
            self.assertEqual(totals['copy'],0)
            self.assertEqual(totals['modified'],0)


if __name__ == '__main__':
    unittest.main()
