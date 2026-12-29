import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ReportPhoneMTP as rpt


class PhysicalMTP(unittest.TestCase):
    folder=Path(__file__).resolve().parents[1]/'Docs/Measurements/phone-mtp'

    def setUp(self):
        self.base=json.loads((self.folder/'off4.json').read_text())

    def test_full_model_records(self):
        output=io.StringIO()
        with redirect_stdout(output):rpt.report(self.folder)
        self.assertIn('1,632 个可见词元',output.getvalue())
        sample=json.loads((self.folder/'normal-chat.json').read_text())
        self.assertEqual(sample['answer'],'5')
        self.assertEqual(sample['usage']['mtpAccepted'],1)
        self.assertTrue((self.folder/'regression.txt').read_text().endswith('PASSED\n'))

    def test_target_ids_and_graph_counts(self):
        for arm,field,value in [('off4','testTokenIDs',[20]),('on3','testDraftBatches',[0,0,0,0]),
                                ('on1','mtpProposed',0),('on3','testDraftBands',60)]:
            rows=json.loads((self.folder/(arm+'.json')).read_text())
            rows[1]['usage'][field]=value
            with TemporaryDirectory() as folder:
                p=Path(folder)
                (p/(arm+'.json')).write_text(json.dumps(rows))
                with self.subTest(arm=arm,field=field),self.assertRaises(ValueError):
                    rpt.read(p,arm,self.base)

    def test_thermal_and_cached_inputs(self):
        for field in ['thermal','cached']:
            rows=json.loads((self.folder/'on3.json').read_text())
            if field=='thermal':rows[-1]['resources']['thermal']=3
            else:rows[-1]['usage']['cached']=4
            with TemporaryDirectory() as folder:
                p=Path(folder)
                (p/'on3.json').write_text(json.dumps(rows))
                with self.subTest(field=field),self.assertRaises(ValueError):
                    rpt.read(p,'on3',self.base)


if __name__=='__main__':unittest.main()
