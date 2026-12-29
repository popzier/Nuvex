"""Run with python3 -B Tests/TestLookahead.py. No model, device or files required."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

if __package__:
    from .CompareLookahead import main, Step
else:
    from CompareLookahead import main, Step


def samples(calls=(1, 2, 3)):
    return [dict(mode="baseline", question=f"题目{i}", input=i + 2, tokens=list(range(n)),
                 targetCalls=n, draftCalls=0, accepted=0, proposedByDepth=[], acceptedByDepth=[],
                 rollbacks=[], verifiedBatches=[n], decodeSeconds=(n-1) * 0.1,
                 firstTokenSeconds=0.1, draftSeconds=0, verifySeconds=n * 0.01, totalSeconds=1)
            for i, n in enumerate(calls)]


def steps(calls=(1, 2, 3)):
    return [Step(i, 150, 180 if i else 150, 123 if i else 0, 38, 174 if i else 144,
                 37, 150, 100, 6000, 0) for n in calls for i in range(n)]


def log(rows):
    return "model loaded\n" + "".join("LES|" + "|".join(map(str, row)) + "\n" for row in rows)


class CompareLookaheadTests(unittest.TestCase):
    def check(self, data, budget=None, baseline=None, candidate=None, success=True):
        args = ["base.json", "candidate.json", "run.log"]
        if budget is not None:
            args.extend(["--budget", str(budget)])
        files = [json.dumps(x if x is not None else samples()) for x in (baseline, candidate)]
        out = StringIO()
        with patch("pathlib.Path.read_text", side_effect=files), \
                patch("pathlib.Path.open", return_value=StringIO(data)), redirect_stdout(out):
            result = main(args)
        if success:
            self.assertEqual(result, 0)
            return out.getvalue()
        self.assertNotEqual(result, 0)
        self.assertEqual(out.getvalue(), "")
        return result

    def test_weighted_speeds_and_coverage(self):
        candidate = samples()
        for row in candidate:
            row["decodeSeconds"] *= 0.5
        result = self.check(log(steps()), candidate=candidate)
        for text in ("10.00 token/s", "20.00 token/s", "raw  900/1872", "adjusted  990/1872",
                     "prev（仅 step > 0）  369/936", "readyHits  954/1872", "onTime  228/234",
                     "done  222/234", "issued  900/936", "correct/issued  600/900",
                     "36000 页次", "failures=0", "未测量物理 I/O"):
            self.assertIn(text, result)

    def test_budget_boundaries(self):
        rows = [r._replace(issued=0, correct=0, pages=0) for r in steps((1, 1, 1))]
        data = samples((1, 1, 1))
        out = self.check(log(rows), 0, data, data)
        self.assertIn("仅预测", out)
        self.assertIn("无可统计样本", out)
        self.assertIn("没有连续解码区间", out)
        rows[0] = rows[0]._replace(pages=1)
        self.check(log(rows), 0, data, data, success=False)
        rows = [r._replace(onTime=39, done=39, issued=312, correct=r.adjusted, readyHits=r.adjusted)
                for r in steps()]
        self.assertIn("issued  1872/1872", self.check(log(rows), 8))
        self.check(log(rows), 4, success=False)
        for budget in (-1, 9, 1.5):
            with self.subTest(budget=budget), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.check("", budget)

    def test_interrupted_first_group_and_late_prediction(self):
        rows = [r._replace(onTime=1, readyHits=5, done=0, issued=0, correct=0, pages=3)
                for r in steps()]
        rows[0] = rows[0]._replace(onTime=0, readyHits=0, pages=0)
        out = self.check(log(rows), 4)
        self.assertIn("15 页次", out)
        self.assertIn("correct/issued  无可统计样本", out)

    def test_sequence_matches_calls_and_question_resets(self):
        rows = steps()
        capped = samples()
        capped[-1]["tokens"].append(3)
        self.assertIn("4 个输出词元，3 次主模型调用", self.check(log(rows), 4, capped, capped))
        for changed in ([], rows[:-1], rows[1:], rows + [rows[0]], rows[:2] + rows[1:],
                        rows[:2] + rows[3:], rows[:3] + rows[3:][::-1]):
            with self.subTest(rows=changed):
                self.assertIn("run.log", self.check(log(changed), success=False))

    def test_malformed_fields_and_impossible_counts(self):
        rows = steps()
        for changes in (dict(raw=313), dict(adjusted=313), dict(prev=313), dict(failures=1),
                        dict(raw="1.2"), dict(prev=-1), dict(step=""), dict(onTime=40),
                        dict(done=39), dict(readyHits=181), dict(readyHits=171),
                        dict(readyHits=305, adjusted=312), dict(issued=147), dict(issued=153),
                        dict(correct=151), dict(correct=0), dict(pages=0), dict(pages=2**64)):
            with self.subTest(changes=changes):
                self.check(log(rows[:-1] + [rows[-1]._replace(**changes)]), success=False)
        for bad in (rows[0][:-1], rows[0] + (0,), rows[0]._replace(prev=1),
                    rows[0]._replace(adjusted=151), rows[0]._replace(correct=145)):
            with self.subTest(row=bad):
                self.check(log([bad] + rows[1:]), success=False)

    def test_no_metrics_for_unmatched_inputs_or_old_format(self):
        for changes in (dict(mode="mtp"), dict(question="不同"), dict(input=1),
                        dict(tokens=[0, 2, 1]), dict(targetCalls=2, verifiedBatches=[2])):
            with self.subTest(changes=changes):
                candidate = samples()
                candidate[-1].update(changes)
                self.check(log(steps()), candidate=candidate, success=False)
        old = samples()
        for row in old:
            for key in ("proposedByDepth", "acceptedByDepth", "rollbacks", "verifiedBatches", "targetCalls"):
                del row[key]
        self.assertIn("targetCalls", self.check(log(steps()), baseline=old, success=False))


if __name__ == "__main__":
    unittest.main()
