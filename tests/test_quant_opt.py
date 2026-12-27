"""Fast checks for quantizer optimization helpers (CPU only)."""
from welq.quant.dedup_cache import QuantDedupCache
from welq.quant.moe_quant import QuantDedupCache as _Q, had_rows_block, had_rows_block_mm, had_cols_block, had_cols_block_mm


def test_quant_dedup_cache_cross_tier_hits_and_eviction():
    cache = QuantDedupCache(max_entries=2)
    calls = []

    def compute(tag):
        def _f():
            calls.append(tag)
            return {'tag': tag, 'bit_error_max': 0.0}
        return _f

    a = cache.get_or_compute(('L3', 'e7', 'w1'), 2.5, compute('a'))
    b = cache.get_or_compute(('L3', 'e7', 'w1'), 2.50, compute('should_not_run'))
    assert a is b and calls == ['a']
    assert cache.hits == 1 and cache.misses == 1
    c = cache.get_or_compute(('L3', 'e7', 'w1'), 3.0, compute('c'))
    assert c is not a and len(c) > 0
    d = cache.get_or_compute(('L4', 'e0', 'w2'), 2.0, compute('d'))
    assert d is not c and len(cache) == 2
    # LRU evicted the oldest key (a)
    assert cache.evictions == 1
    assert cache.get(('L3', 'e7', 'w1'), 2.5) is None
    assert cache.misses == 4
    cache.clear()
    assert cache.stats() == dict(size=0, hits=0, misses=0, evictions=0, max_entries=2)


def test_quant_dedup_cache_unbounded_tiers():
    cache = QuantDedupCache()
    for tier, rate in enumerate((2.5, 2.8, 3.0)):
        cache.get_or_compute('same_matrix', rate, lambda r=rate: {'rate': r})
    # identical (matrix_id, rate) across tiers must hit, different rates miss
    assert cache.get_or_compute('same_matrix', 2.5, lambda: (_ for _ in ()).throw(AssertionError()))['rate'] == 2.5
    assert cache.stats()['hits'] == 1 and cache.stats()['misses'] == 3 and len(cache) == 3


def test_hadamard_dense_fast_path_matches_butterfly_small():
    import torch
    torch.manual_seed(3)
    x = torch.randn(2, 256, 128)
    for b in (128, 256):
        if x.shape[1] % b == 0:
            y0 = had_rows_block(x, b)
            y1 = had_rows_block_mm(x, b)
            assert float((y0 - y1).abs().max()) < 2e-5
    x2 = torch.randn(2, 128, 256)
    for b in (128, 256):
        y0 = had_cols_block(x2, b)
        y1 = had_cols_block_mm(x2, b)
        assert float((y0 - y1).abs().max()) < 2e-5
