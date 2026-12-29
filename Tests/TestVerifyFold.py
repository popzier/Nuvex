import unittest
from VerifyFold import LAYERS, SLOT, replay, validate


def batch(width, start=0):
    return [bytes(range(start,start+8))*width]*40


class FoldTests(unittest.TestCase):
    def test_admission_and_size(self):
        pair = batch(2)
        self.assertEqual(replay([pair],LAYERS)["packs"],0)
        self.assertEqual(replay([pair,pair],LAYERS)["packs"],LAYERS)
        hot = replay([pair,pair,pair], LAYERS)
        self.assertEqual(hot["occupied"],LAYERS*SLOT)
        self.assertEqual(hot["lookups"],3*8*LAYERS)
        self.assertEqual(hot["hits"],LAYERS)
        self.assertEqual(replay([batch(4)],LAYERS)["packs"],LAYERS)

    def test_initial_cold(self):
        c = dict(mib=256, threshold=4, planes=1, before=1000, after=100,
                 pressureAt=0, releasedAt=1, bytes=267845632, releaseSeconds=0.002,
                 occupied=0, resets=0, lookups=8*LAYERS, hits=0, packs=0,
                 evictions=0, batches=LAYERS)
        row = dict(mode="dynamic",draftBands=24,tokens=[1],cache=c,targetCalls=1,verifiedBatches=[0,1,0,0])
        validate(row,"fold",[batch(2)])
        for name,value in (("threshold",2),("lookups",0),("hits",1),("bytes",257<<20),
                           ("packs",1),("occupied",SLOT),("planes",3),("batches",40)):
            with self.subTest(key=name), self.assertRaises(ValueError):
                validate({**row,"cache":{**c,name:value}},"fold",[batch(2)])

    def test_alignment_and_no_candidate(self):
        c = dict(mib=256,threshold=4,planes=1,before=500,after=100,
                 pressureAt=0,releasedAt=2,bytes=267845632,releaseSeconds=0.001,
                 occupied=0,resets=0,lookups=8*LAYERS,hits=0,packs=0,
                 evictions=0,batches=LAYERS)
        row = dict(mode="dynamic",draftBands=24,tokens=[1,2],cache=c,targetCalls=2,verifiedBatches=[1,1,0,0])
        validate(row,"fold",[batch(2),batch(1)])
        with self.assertRaises(ValueError):
            validate(row,"fold",[batch(2),batch(3)])


if __name__ == "__main__":
    unittest.main()
