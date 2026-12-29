"""Exercise b13721 CPU pool selection on synthetic masks, including over-budget examples."""
import random

NEG = float('-inf')


def selection(scores, members, tails, n_kv, group, budget):
    # b13721 sorts the top-k picks back into ascending pool ID order on CPU.
    # n_group==1 preserves dead slots. n_group>1 compacts the union of live
    # pools while retaining each row's visibility and its separate extra cells.
    k = min(len(members), budget // len(members[0]))
    picks = [sorted(range(len(row)), key=row.__getitem__, reverse=True)[:k]
             for row in scores]
    pad = group * ((len(members[0]) * k + len(tails[0]) + 255) // 256 * 256)
    result = []
    for first in range(0, len(scores), group):
        flags = [0] * len(members)
        for j, row in enumerate(picks[first:first+group]):
            for pool in row:
                if scores[first+j][pool] > NEG:
                    flags[pool] |= 1 << j
        cells = []
        order = sorted(picks[first]) if group == 1 else range(len(members))
        for p in order:
            if group > 1 and not flags[p]:
                continue
            for cell in members[p]:
                cells.append((cell, flags[p]) if flags[p] and 0 <= cell < n_kv else (-1, 0))
        for j in range(group):
            row = first + j
            for e in range(len(tails[0])):
                cell = tails[row][e] if row < len(tails) else -1
                cells.append((cell, 1 << j) if 0 <= cell < n_kv else (-1, 0))
        if len(cells) > pad:
            raise ValueError("cell count exceeds padded length")
        result.append(cells + [(-1, 0)] * (pad - len(cells)))
    return result


def check_masks():
    rng = random.Random(41)
    cases = 0
    for kpool in (2, 4, 8):
        budget = 2048
        cap = budget // kpool
        for n in (1, 64, cap-1, cap):
            for rows, group in ((1,1), (2,1), (4,1), (8,1), (9,8), (32,8)):
                n_kv = n * kpool + kpool
                members = [list(range(i*kpool, (i+1)*kpool)) for i in range(n)]
                rng.shuffle(members)
                tails = [[n_kv - kpool + k if k < t % kpool else n_kv
                          for k in range(kpool-1)] for t in range(rows)]
                # Same graph shape reused with new row masks and cell mappings.
                for step in (0, 1, 2):
                    rng.shuffle(members)
                    active = [[step == 1 or (step == 2 and (i+t)%3 == 0)
                               for i in range(n)] for t in range(rows)]
                    tied = [[0 if live else NEG for live in row] for row in active]
                    other = [[rng.randrange(4096) if live else NEG for live in row] for row in active]
                    a = selection(tied, members, tails, n_kv, group, budget)
                    b = selection(other, members, tails, n_kv, group, budget)
                    if a != b:
                        raise ValueError((kpool, n, rows, group, step))
                    cases += 1
        # Just over the budget the order of scores can change the selected set.
        n = cap + 1
        members = [list(range(i*kpool,(i+1)*kpool)) for i in range(n)]
        n_kv = n*kpool
        tails = [[n_kv] * (kpool-1)]
        ascending = selection([list(range(n))], members, tails, n_kv, 1, budget)
        descending = selection([list(reversed(range(n)))], members, tails, n_kv, 1, budget)
        if ascending == descending:
            raise ValueError("missing over-budget counterexample")
    print(f"Selection-rule checks passed for {cases} all-pool cases and 3 over-budget counterexamples")


if __name__ == "__main__":
    check_masks()
