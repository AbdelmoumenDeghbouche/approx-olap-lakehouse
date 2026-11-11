"""The sketches keep their promises. Run: python -m pytest -q"""
import random

from lakehouse.sketches import CountMin, HyperLogLog


def test_hll_large_count_within_three_standard_errors():
    hll = HyperLogLog(p=11)
    for i in range(100_000):
        hll.add(f"user-{i}")
    assert abs(hll.estimate() - 100_000) / 100_000 < 3 * 1.04 / 2048 ** 0.5     # 3 x 2.3 %


def test_hll_small_count_uses_linear_counting():
    hll = HyperLogLog(p=11)
    for i in range(100):
        hll.add(f"user-{i}")
        hll.add(f"user-{i}")                                                   # duplicates change nothing
    assert abs(hll.estimate() - 100) <= 5


def test_hll_merge_equals_one_sketch_over_everything():
    a, b, both = HyperLogLog(), HyperLogLog(), HyperLogLog()
    for i in range(5_000):
        (a if i % 2 else b).add(str(i))
        both.add(str(i))
    assert a.merge(b).registers == both.registers


def test_countmin_never_undercounts_and_merges():
    rng = random.Random(0)
    items = [f"p{int(rng.paretovariate(1.2))}" for _ in range(20_000)]          # skewed, like products
    left, right, whole = CountMin(200, 4), CountMin(200, 4), CountMin(200, 4)
    for i, x in enumerate(items):
        (left if i % 2 else right).add(x)
        whole.add(x)
    left.merge(right)
    assert (left.table == whole.table).all()
    truth = {x: items.count(x) for x in set(items[:300])}
    assert all(whole.estimate(x) >= n for x, n in truth.items())


def test_countmin_answers_with_the_smallest_counter():
    # 2,000 items, each added 5 times: N = 10,000 over 100 columns, so one row over-counts by ~100 on average.
    # Taking the minimum of 4 rows must do better than one row; taking the maximum would do worse.
    cms = CountMin(width=100, depth=4)
    for _ in range(5):
        for k in range(2_000):
            cms.add(f"i{k}")
    mean_over = sum(cms.estimate(f"i{k}") - 5 for k in range(2_000)) / 2_000
    assert mean_over < (10_000 - 5) / 100
