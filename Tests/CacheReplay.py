"""Cold-cache expert traffic for one question. Misses count logical weight bytes, not disk I/O."""
from collections import Counter, OrderedDict, defaultdict


def _online(requests, budget, hybrid=False):
    """LRU in bytes. The hybrid runs on one layer and protects up to half its slots by frequency."""
    cache = OrderedDict()
    freq = Counter()
    used = missed = 0
    for step, (layer, row, size) in enumerate(requests):
        keys = [(layer, e) for e in row]
        # Reserve all hits before choosing victims, even when the first request misses.
        hits = {k for k in keys if k in cache}
        missed += (len(keys) - len(hits)) * size
        admit = min(len(keys), budget // size) - len(hits)
        used += admit * size
        for k in hits:
            del cache[k]  # Still charged, reinserted in request order below.
        if hybrid:
            if step and step % 32 == 0:
                freq = Counter({k: v // 2 for k, v in freq.items() if v >= 2})
            freq.update(keys)
            if used > budget:
                slots = budget // size
                protect = min(slots // 2, slots - len(hits) - admit)
                # Break frequency ties in favor of the most recent entry.
                hot = set(sorted(reversed(cache), key=freq.__getitem__, reverse=True)[:protect])
                for k in list(cache):
                    if used <= budget:
                        break
                    if k not in hot:
                        used -= cache.pop(k)
        else:
            while used > budget:
                used -= cache.popitem(last=False)[1]
        for k in keys:
            if k not in hits:
                if not admit:
                    continue  # Stream excess experts without retaining them.
                admit -= 1
            cache[k] = size
    return missed


def _admission(trace, slots):
    """Count requests, including bypasses. Decide retention after computing the batch."""
    freq = Counter()
    cache = {}  # Insertion order is the recency tie-breaker.
    misses = 0
    for step, row in enumerate(trace):
        misses += sum(e not in cache for e in row)
        if step and step % 32 == 0:
            freq = Counter({e: v // 2 for e, v in freq.items() if v >= 2})
        freq.update(row)
        for e in row:
            cache.pop(e, None)
            cache[e] = None
        if len(cache) > slots:
            for e in sorted(cache, key=freq.__getitem__)[:len(cache)-slots]:
                del cache[e]
    return misses


def _belady(trace, slots):
    """Offline per-layer lower bound. After serving a batch, even new entries may bypass."""
    future = defaultdict(list)
    for t in reversed(range(len(trace))):
        for e in trace[t]:
            future[e].append(t)
    cache = {}
    misses = 0
    for row in trace:
        misses += sum(e not in cache for e in row)
        for e in row:
            future[e].pop()
            if future[e]:
                cache[e] = future[e][-1]
            else:
                cache.pop(e, None)
        if len(cache) > slots:
            cache = dict(sorted(cache.items(), key=lambda item: item[1])[:slots])
    return misses


def replay(batches, sizes, budget):
    """Return {policy: (requested_bytes, missed_bytes)}. Call separately for each question."""
    if type(budget) is not int or budget < 0 or len(sizes) != 40 or any(
            type(s) is not int or s <= 0 for s in sizes):
        raise ValueError("Expected a nonnegative byte budget and 40 positive expert sizes")
    total = 0
    for batch in batches:
        if len(batch) != len(sizes):
            raise ValueError("Expected exactly 40 layers per batch")
        for row, size in zip(batch, sizes):
            if (any(type(e) is not int or not 0 <= e < 256 for e in row)
                    or len(set(row)) != len(row)):
                raise ValueError("Expected distinct expert IDs in 0..255 for each layer")
            total += len(row) * size

    # Every layer has 256 experts, hence equal slot counts are proportional in bytes.
    slots = budget // sum(sizes)
    stream = ((i, row, sizes[i]) for batch in batches for i, row in enumerate(batch))
    result = {"global_lru": (total, _online(stream, budget))}
    lru = hybrid = admission = ideal = 0
    for i, size in enumerate(sizes):
        trace = [batch[i] for batch in batches]
        requests = [(i, row, size) for row in trace]
        lru += _online(requests, slots * size)
        hybrid += _online(requests, slots * size, hybrid=True)
        admission += _admission(trace, slots) * size
        ideal += _belady(trace, slots) * size
    result.update(layer_lru=(total, lru), layer_hybrid=(total, hybrid),
                  layer_admit=(total, admission), layer_belady=(total, ideal))
    return result
