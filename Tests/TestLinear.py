from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import unittest

import ReplayCandidates as drafts
from ReportLinear import SAVED, app_report, engine, matrices, parse
from ReportResident import budget, trace, verify


class LinearProjection(unittest.TestCase):
    folder = SAVED / 'linear-engine'

    def test_controls(self):
        with redirect_stdout(io.StringIO()):
            matrices(self.folder)
            engine(self.folder)
            engine(self.folder/'held', True)
            app_report(self.folder, SAVED/'linear-app')
            for task in ['code','chat']:
                drafts.profile(self.folder/'probes', task)
                verify(self.folder/'resident', task)

    def test_invalid_projection(self):
        lines = (self.folder/'projection.txt').read_text().splitlines()
        for case in [lines[:-1], lines+lines[1:2], lines[:1]+lines[2:]]:
            with self.assertRaises(ValueError):
                parse(case, 'projection')
        for index, v in [(3,'8'), (5,'0'), (7,'1'), (9,'6'), (11,'139'), (13,'nan'), (16,'inf')]:
            fields = lines[4].split()
            fields[index] = v
            with self.subTest(field=index, value=v), self.assertRaises(ValueError):
                parse(lines[:4] + [' '.join(fields)] + lines[5:], 'projection')

    def test_lift(self):
        p = dict(ids=[12, 13, 14], gaps=[5.,3.,2.], seconds=[1,2,3], thirds=[4,5,6], thirdGaps=[5.,3.,2.])
        def cost(plan, hits=0):
            return drafts.choose(p, [1]*hits, plan, 1., 2.)[1]
        self.assertEqual(cost('dynamic'),1)
        self.assertEqual(cost('high'),3)
        p['gaps'][0] = 4.99
        self.assertEqual(cost('high',12),1)
        self.assertEqual(cost('high',13),3)
        p['gaps'][1] = 2.99
        self.assertEqual(cost('high',13),2)
        p['gaps'][0] = 2.99
        self.assertEqual(cost('high',16),1)

    def test_rank_integrity(self):
        row = json.loads((self.folder/'probes/chat.json').read_text())[1]
        p = row['probes'][0]
        for key, value in [('seconds',p['ids']),('thirds',[]),('maskHex','0'),('thirdGaps',[-1]*len(p['ids']))]:
            bad = deepcopy(row)
            bad['probes'][0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                drafts.validate(bad, row)

    def test_actual_kernels(self):
        rows = [dict(verifiedBatches=[0,1,0,0],targetCalls=1)]
        good = 'LINEAR|3|2|413|140|30'
        trace(rows,3,iter([good]))
        for i,value in [(0,'BAD'),(1,'0'),(2,'3'),(3,'412'),(4,'0'),(5,'29'),(5,'31')]:
            fields = good.split('|')
            fields[i] = value
            with self.subTest(index=i), self.assertRaises(ValueError):
                trace(rows,3,iter(['|'.join(fields)]))
        with self.assertRaises(ValueError):
            trace(rows,3,iter([]))

    def test_verification_budget(self):
        short = dict(tokens=[1,2],targetCalls=1,draftSeconds=.005,verifySeconds=.030)
        long = dict(tokens=[1,2,3,4],targetCalls=1,draftSeconds=.005,verifySeconds=.040)
        # Each answer has its own first token. No single-token warmups.
        self.assertEqual(budget([short, long]), (4, 2, 2., .01, 35., 5.))


if __name__ == '__main__':
    unittest.main()
