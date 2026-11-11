"""Range-count queries over a 2-D cube A[day, score] = number of reviews. Three ways to store A.

The query: "how many reviews from day d1 to day d2 (inclusive) with a score from s1 to s2?"
Days and scores are array positions: day 0 is the first review date, score position 0 means 1 star.

full array    exact. Reads every cell inside the range: up to 4,768 days x 5 scores.
prefix sums   exact, same size. Reads 4 cells, whatever the range (Ho et al., SIGMOD 1997).
histogram     approximate and smaller. Days are cut into buckets; it stores one total per
              (bucket, score) and assumes the reviews inside a bucket are spread evenly over its days.
"""
import numpy as np


def scan(A, d1, d2, s1, s2) -> int:
    return int(A[d1:d2 + 1, s1:s2 + 1].sum())


class PrefixSumCube:
    """P[i, j] = sum of A over days < i and score positions < j. Any rectangle is then 4 lookups:
    big corner, minus the strip left of it, minus the strip below it, plus the corner removed twice."""

    def __init__(self, A):
        self.P = np.zeros((A.shape[0] + 1, A.shape[1] + 1), dtype=np.int64)
        self.P[1:, 1:] = A.cumsum(axis=0).cumsum(axis=1)

    def query(self, d1, d2, s1, s2) -> int:
        P = self.P
        return int(P[d2 + 1, s2 + 1] - P[d1, s2 + 1] - P[d2 + 1, s1] + P[d1, s1])


class BucketHistogram:
    """`starts`: the first day of each bucket, beginning with 0. Bucket k covers [starts[k], starts[k+1])."""

    def __init__(self, A, starts):
        self.starts = np.asarray(starts)
        self.ends = np.append(self.starts[1:], A.shape[0])
        self.totals = np.add.reduceat(A, self.starts, axis=0)        # shape: (buckets, scores)

    def query(self, d1, d2, s1, s2) -> float:
        overlap = np.clip(np.minimum(self.ends, d2 + 1) - np.maximum(self.starts, d1), 0, None)
        share = overlap / (self.ends - self.starts)                  # fraction of each bucket inside the range
        return float(share @ self.totals[:, s1:s2 + 1].sum(axis=1))

    @property
    def stored_values(self) -> int:                                   # totals + bucket boundaries
        return self.totals.size + self.starts.size


def equi_width(n_days: int, buckets: int):
    """Every bucket spans the same number of days."""
    return np.unique(np.linspace(0, n_days, buckets, endpoint=False).astype(int))


def equi_depth(reviews_per_day, buckets: int):
    """Every bucket holds about the same number of reviews: quiet years get wide buckets, busy months
    get narrow ones, so the "evenly spread" assumption is wrong by less where the data is."""
    cum = np.cumsum(reviews_per_day)
    targets = cum[-1] * np.arange(1, buckets) / buckets
    cuts = np.searchsorted(cum, targets, side="left") + 1             # a bucket ends on the day it fills
    return np.unique(np.concatenate([[0], cuts[cuts < len(reviews_per_day)]]))
