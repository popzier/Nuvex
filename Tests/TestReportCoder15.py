import tempfile
import unittest
from pathlib import Path

from ReportCoder15 import run_check


class CodeEvaluationTests(unittest.TestCase):
    def test_reference_import_does_not_repair_generated_code(self):
        source = '''
def top_k_frequent(nums, k):
    if k <= 0 or not nums: return []
    counts = Counter(nums)
    return sorted(counts, key=lambda n: (-counts[n], n))[:k]
'''
        with tempfile.TemporaryDirectory() as folder:
            result = run_check(source, 2, Path(folder))
        self.assertFalse(result['passed'])
        self.assertIn('NameError', result['error'])
        self.assertIn('Counter', result['error'])

    def test_standalone_correct_answer_passes(self):
        source = '''
from collections import Counter
def top_k_frequent(nums, k):
    if k <= 0 or not nums: return []
    counts = Counter(nums)
    return sorted(counts, key=lambda n: (-counts[n], n))[:k]
'''
        with tempfile.TemporaryDirectory() as folder:
            result = run_check(source, 2, Path(folder))
        self.assertTrue(result['passed'], result)
        self.assertEqual(result['checks'], 210)


if __name__ == '__main__':
    unittest.main()
