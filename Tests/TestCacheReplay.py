import unittest
from itertools import combinations, product

if __package__:
    from .CacheReplay import _belady, replay
else:
    from CacheReplay import _belady, replay


def batches(*rows):
    return [[row] + [[] for _ in range(39)] for row in rows]


def optimum(trace, slots):
    """Enumerate all legal post-batch sets, including bypass, on a tiny trace."""
    costs = {frozenset(): 0}
    for row in map(frozenset, trace):
        after = {}
        for old, cost in costs.items():
            cost += len(row - old)
            for n in range(slots + 1):
                for choice in combinations(row | old, n):
                    key = frozenset(choice)
                    after[key] = min(cost, after.get(key, cost))
        costs = after
    return min(costs.values())


class CacheReplayTests(unittest.TestCase):
    def test_cold_restarts_and_byte_weighting(self):
        trace = batches([0, 1], [1, 0])
        trace[0][1] = trace[1][1] = [0]
        sizes = [7, 3] + [1] * 38
        for _ in range(2):
            result = replay(trace, sizes, sum(sizes) * 2)
            self.assertEqual(len(result), 5)
            self.assertEqual(set(result.values()), {(34, 17)})
        self.assertEqual(set(replay([], sizes, 1).values()), {(0, 0)})
        self.assertEqual(set(replay(trace, sizes, 0).values()), {(34, 34)})

    def test_global_lru_charges_bytes_across_layers(self):
        trace = batches([0], [1], [1])
        trace[0][1] = trace[2][1] = [0, 1]
        result = replay(trace, [6, 2] + [1] * 38, 10)
        # Loading the second big entry evicts the old big entry, leaving both small entries.
        self.assertEqual(result["global_lru"], (26, 16))
        self.assertEqual(result["layer_lru"], (26, 26))

    def test_pinned_hits_and_overflow(self):
        trace = batches([0, 1], [2, 3, 0], [2, 0], [3])
        for key in ("global_lru", "layer_lru", "layer_hybrid"):
            sizes = [50] + [1] * 39
            budget = 100 if key == "global_lru" else 2 * sum(sizes)
            # 0 stays pinned, 2 is admitted, 3 bypasses and must be read again.
            self.assertEqual(replay(trace, sizes, budget)[key], (8 * 50, 5 * 50))

    def test_hot_entries_and_aging(self):
        trace = batches([0], [0], [0], [1], [2], [3], [0])
        result = replay(trace, [1] * 40, 120)
        self.assertEqual(result["layer_lru"], (7, 5))
        self.assertEqual(result["layer_hybrid"], (7, 4))
        self.assertEqual(result["layer_belady"], (7, 4))
        result = replay(batches([0], [0], [0], [1, 2], [0]), [1] * 40, 80)
        self.assertEqual(result["layer_hybrid"], (6, 4))
        self.assertEqual(result["layer_admit"], (6, 3))
        aged = batches(*([[i % 17] for i in range(100)]))
        self.assertLessEqual(replay(aged, [1] * 40, 120)["layer_belady"][1], 100)

    def test_realistic_budgets(self):
        sizes = [740000] * 40
        trace = batches(list(range(32)), list(range(32)))
        for mib, misses in [(768, 37), (2048, 32)]:
            result = replay(trace, sizes, mib << 20)
            for policy in ("layer_lru", "layer_hybrid", "layer_belady"):
                self.assertEqual(result[policy], (64 * sizes[0], misses * sizes[0]))

    def test_belady_against_exhaustive_optimum(self):
        rows = [c for n in range(4) for c in combinations(range(3), n)]
        for trace in product(rows, repeat=4):
            for slots in (1, 2):
                self.assertEqual(_belady(trace, slots), optimum(trace, slots), (trace, slots))

    def test_invalid(self):
        for trace in ([[[]]], batches([1, 1]), batches([True]), batches([-1]), batches([256])):
            with self.assertRaises(ValueError):
                replay(trace, [1] * 40, 100)
        for sizes, budget in (([1] * 39, 10), ([1] * 40, -1), ([0] * 40, 5)):
            with self.assertRaises(ValueError):
                replay([], sizes, budget)


if __name__ == "__main__":
    unittest.main()
