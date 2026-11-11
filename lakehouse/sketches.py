"""Two "sketches": tiny summaries that answer one question about a huge set, approximately.

HyperLogLog  How many DISTINCT items?      2,048 one-byte registers, typical error 1.04/sqrt(2048) = 2.3 %
Count-Min    How often did item X appear?  4 rows x 2,000 counters, never under-counts

Both MERGE: build one sketch per partition (on different machines), combine them, and you get exactly the
sketch you would have built over all the data at once. That is what makes them fit Spark: each task
summarises its own partition, and only the small sketches travel over the network, never the data.
"""
import hashlib
import math

import numpy as np


def hash64(item: str, key: int = 0) -> int:
    """64-bit hash that is identical in every process. Python's built-in hash() changes per process,
    which would make sketches built on different workers impossible to merge."""
    return int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8, key=bytes([key])).digest(), "big")


class HyperLogLog:
    """Count distinct items. Idea: in random 64-bit hashes, a run of k leading zero bits shows up about
    once every 2^k distinct items. So the longest run seen tells you roughly how many distinct items
    passed. One run is noisy, so the hash's first p bits pick one of m = 2^p registers, each register
    keeps its own longest run, and the estimate averages them (a harmonic mean)."""

    def __init__(self, p: int = 11):
        self.p, self.m = p, 1 << p
        self.registers = bytearray(self.m)

    def add(self, item: str):
        x = hash64(item)
        bucket = x >> (64 - self.p)                   # first p bits: which register
        rest = x & ((1 << (64 - self.p)) - 1)         # remaining 64-p bits
        rank = (64 - self.p) - rest.bit_length() + 1  # leading zeros in `rest`, plus one
        if rank > self.registers[bucket]:
            self.registers[bucket] = rank

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        self.registers = bytearray(map(max, self.registers, other.registers))
        return self

    def estimate(self) -> float:
        m = self.m
        alpha = 0.7213 / (1 + 1.079 / m)              # bias correction from the HyperLogLog paper
        raw = alpha * m * m / sum(2.0 ** -r for r in self.registers)
        zeros = self.registers.count(0)
        if raw <= 2.5 * m and zeros:                  # few items: count empty registers instead
            return m * math.log(m / zeros)
        return raw

    @property
    def size_bytes(self) -> int:
        return len(self.registers)


class CountMin:
    """Count how often each item appears. Each of `depth` rows has its own hash function and `width`
    counters; adding an item adds 1 to one counter per row. Other items may land on the same counters
    (collisions) and only ever ADD, so every counter is >= the true count, and the smallest of the
    `depth` counters is the best answer. Guarantee (Cormode & Muthukrishnan): with probability
    1 - e^-depth, the over-count is at most (e / width) * total items added."""

    def __init__(self, width: int = 2_000, depth: int = 4):
        self.width, self.depth = width, depth
        self.table = np.zeros((depth, width), dtype=np.int64)

    def _columns(self, item: str):
        return [hash64(item, key=row) % self.width for row in range(self.depth)]

    def add(self, item: str, count: int = 1):
        for row, col in enumerate(self._columns(item)):
            self.table[row, col] += count

    def estimate(self, item: str) -> int:
        return int(min(self.table[row, col] for row, col in enumerate(self._columns(item))))

    def merge(self, other: "CountMin") -> "CountMin":
        self.table += other.table
        return self

    def guarantee(self, total: int):
        """(max over-count, probability it holds) for a stream of `total` items."""
        return math.e / self.width * total, 1 - math.exp(-self.depth)

    @property
    def size_bytes(self) -> int:
        return self.table.nbytes
