"""The three range-cube structures agree where they must. Run: python -m pytest -q"""
import numpy as np

from lakehouse.range_cube import BucketHistogram, PrefixSumCube, equi_depth, equi_width, scan

rng = np.random.default_rng(0)
A = rng.poisson(3, size=(400, 5))


def _random_query():
    d1 = int(rng.integers(0, 400)); d2 = int(rng.integers(d1, 400))
    s1 = int(rng.integers(0, 5)); s2 = int(rng.integers(s1, 5))
    return d1, d2, s1, s2


def test_prefix_sums_equal_scanning():
    P = PrefixSumCube(A)
    for _ in range(500):
        q = _random_query()
        assert P.query(*q) == scan(A, *q)


def test_one_bucket_per_day_is_exact():
    H = BucketHistogram(A, np.arange(400))
    for _ in range(200):
        q = _random_query()
        assert abs(H.query(*q) - scan(A, *q)) < 1e-9


def test_queries_on_bucket_edges_are_exact_and_totals_preserved():
    for starts in (equi_width(400, 16), equi_depth(A.sum(axis=1), 16)):
        H = BucketHistogram(A, starts)
        assert abs(H.query(0, 399, 0, 4) - A.sum()) < 1e-9
        k = len(starts) // 2                                       # a range that is exactly whole buckets
        assert abs(H.query(int(starts[1]), int(starts[k]) - 1, 1, 3) - scan(A, int(starts[1]), int(starts[k]) - 1, 1, 3)) < 1e-9


def test_equi_depth_balances_reviews():
    per_day = np.r_[np.zeros(300, int), np.full(100, 50)]           # quiet start, busy end
    starts = equi_depth(per_day, 10)
    totals = np.add.reduceat(per_day, starts)
    assert totals.max() <= 2 * totals[totals > 0].min()
