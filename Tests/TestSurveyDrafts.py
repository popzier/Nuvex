import copy
import unittest

from SurveyDrafts import END, choose, replay, validate


class ProbeTests(unittest.TestCase):
    def test_access_after_charge(self):
        self.assertEqual(choose([8, 9, 9], [1]*12, 3, 3), 1)
        self.assertEqual(choose([3, 2, 8], [1]*13, 3, 3), 2)
        self.assertEqual(choose([3, 2, 0], [1]*13, 3, 3), 2)
        self.assertEqual(choose([1, 1, 1], [], 3, -1), 3)
        self.assertEqual(choose([], [], 3, 3), 0)

    @staticmethod
    def sample():
        return {"tokens": [17, 41, 90], "input": 37, "question": "test", "draftBands": 24,
                "eog": END, "probes": [
                    {"ids": [41, 25, END], "gaps": [8, 1, 2]},
                    {"ids": [90, END], "gaps": [1, 1]},
                    {"ids": [END], "gaps": [7]}]}

    def test_partial_and_end(self):
        sample = self.sample()
        validate(sample, sample)
        actual = replay(sample, 3, -1)
        self.assertEqual(actual["verifiedBatches"], [0, 1, 0, 1])
        self.assertEqual(actual["acceptedByDepth"], [2, 0, 0])
        self.assertEqual(actual["rollbacks"], [0, 1, 0])
        sample["probes"][0]["ids"][1] = 90
        actual = replay(sample, 3, -1)
        self.assertEqual(actual["verifiedBatches"], [0, 0, 0, 1])
        self.assertEqual(actual["acceptedByDepth"], [1, 1, 1])

    def test_truncated(self):
        sample = {"tokens": [2]*256, "input": 37, "question": "test", "draftBands": 24,
                  "probes": [{"ids": [2]*min(7,254-i), "gaps": [4]*min(7,254-i)} for i in range(255)]}
        validate(sample, sample)
        result = replay(sample, 7, -1)
        self.assertEqual(result["targetCalls"] + result["accepted"], 255)
        self.assertEqual(result["verifiedBatches"][7], 31)
        self.assertEqual(result["verifiedBatches"][6], 1)

    def test_invalid(self):
        good = self.sample()
        for change in (lambda r: r.pop("eog"), lambda r: r["probes"].pop(),
                       lambda r: r["probes"][0]["gaps"].pop(),
                       lambda r: r["probes"][0]["gaps"].__setitem__(0, float("nan")),
                       lambda r: r["probes"][0]["ids"].__setitem__(0, END),
                       lambda r: r["probes"][0]["ids"].__setitem__(-1, 42)):
            sample = copy.deepcopy(good)
            change(sample)
            with self.assertRaises(ValueError):
                validate(sample, good)


if __name__ == "__main__":
    unittest.main()
