"""Stage 6: range-count queries over a (day x score) cube - exact scan, prefix sums, compressed histograms.

1. Spark aggregates silver into A[day, score] (4,768 days x 5 scores) - the cube we query.
2. Two workloads of 1,000 random queries each (a day range of 1 day to 13 years, log-uniform, and a
   score range). They differ in WHERE the day range starts:
     uniform_over_time  any day is equally likely to be asked about
     follows_the_data   a day is asked about in proportion to its number of reviews (busy periods)
3. Every exact structure must agree with the others, and with Spark scanning the lake.
4. Histograms of 24 to 768 buckets, built two ways, are scored on error against storage, per workload.
"""
import math
import time
from datetime import timedelta

import numpy as np
from pyspark.sql import functions as F

from lakehouse import config, scan_metrics
from lakehouse.range_cube import BucketHistogram, PrefixSumCube, equi_depth, equi_width, scan

WIDTH_CLASSES = [(1, 7, "up to a week"), (8, 31, "up to a month"), (32, 366, "up to a year"),
                 (367, 10**6, "more than a year")]


def _build_cube(spark):
    s = spark.table(config.SILVER)
    first = s.select(F.min(F.to_date("review_ts"))).first()[0]
    cells = s.groupBy(F.datediff(F.to_date("review_ts"), F.lit(first)).alias("day"), "score").count().collect()
    A = np.zeros((max(r["day"] for r in cells) + 1, 5), dtype=np.int64)
    for r in cells:
        A[r["day"], r["score"] - 1] = r["count"]
    return A, first


def _workload(per_day, rng, follow_data):
    n_days, qs = len(per_day), []
    for _ in range(config.RANGE_QUERIES):
        width = min(n_days, int(round(math.exp(rng.uniform(0, math.log(n_days))))))
        starts = n_days - width + 1                            # a range must fit inside the data
        if follow_data:
            w = per_day[:starts].astype(float)
            d1 = int(rng.choice(starts, p=w / w.sum())) if w.sum() else 0
        else:
            d1 = int(rng.integers(0, starts))
        s1 = int(rng.integers(0, 5))
        qs.append((d1, d1 + width - 1, s1, int(rng.integers(s1, 5))))
    return qs


def _errors(est, truth, mask):
    rel = np.abs(est[mask] - truth[mask]) / truth[mask]
    return {"median_rel_error": round(float(np.median(rel)), 4),
            "p90_rel_error": round(float(np.quantile(rel, 0.9)), 4),
            "share_within_10pct": round(float((rel <= 0.10).mean()), 3)}


def _score_histograms(A, queries, truth):
    mask = truth >= config.RANGE_MIN_TRUE       # relative error on tiny answers says nothing useful
    widths = np.array([q[1] - q[0] + 1 for q in queries])
    rows = []
    for buckets in config.HIST_BUCKETS:
        for method, starts in (("equi_width", equi_width(A.shape[0], buckets)),
                               ("equi_depth", equi_depth(A.sum(axis=1), buckets))):
            H = BucketHistogram(A, starts)
            est = np.array([H.query(*q) for q in queries])
            row = {"buckets": buckets, "method": method, "stored_values": H.stored_values,
                   "share_of_full_cube": round(H.stored_values / A.size, 4), **_errors(est, truth, mask)}
            if buckets == 192:
                row["by_query_width"] = {label: _errors(est, truth, mask & (widths >= lo) & (widths <= hi))
                                         for lo, hi, label in WIDTH_CLASSES}
            rows.append(row)
    return {"queries_scored": int(mask.sum()), "histograms": rows}


def _work_per_query(A, P, queries):
    """Cells each structure must touch, and wall time in NumPy (tiny arrays, so time is mostly overhead)."""
    H = BucketHistogram(A, equi_width(A.shape[0], 192))
    cells = {"scan_full_array": np.mean([(d2 - d1 + 1) * (s2 - s1 + 1) for d1, d2, s1, s2 in queries]),
             "prefix_sums": 4,
             "histogram_192": np.mean([((H.ends > d1) & (H.starts <= d2)).sum() * (s2 - s1 + 1)
                                       for d1, d2, s1, s2 in queries])}
    us = {}
    for name, fn in (("scan_full_array", lambda *q: scan(A, *q)), ("prefix_sums", P.query),
                     ("histogram_192", H.query)):
        t0 = time.perf_counter()
        for q in queries:
            fn(*q)
        us[name] = round((time.perf_counter() - t0) / len(queries) * 1e6, 1)
    return {"avg_cells_read": {k: round(float(v), 1) for k, v in cells.items()}, "microseconds": us}


def run(spark):
    A, first = _build_cube(spark)
    P = PrefixSumCube(A)
    rng = np.random.default_rng(config.SEED)
    workloads = {name: _workload(A.sum(axis=1), rng, follow)
                 for name, follow in (("uniform_over_time", False), ("follows_the_data", True))}
    for qs in workloads.values():
        assert all(P.query(*q) == scan(A, *q) for q in qs), "prefix sums disagree with scanning"

    # The in-memory cube must match the lake itself: re-ask 5 queries to Spark over silver.
    lake_checks = []
    for d1, d2, s1, s2 in workloads["uniform_over_time"][:5]:
        start, stop = first + timedelta(days=d1), first + timedelta(days=d2 + 1)
        df = spark.table(config.SILVER).where(
            f"review_ts >= '{start}' AND review_ts < '{stop}' AND score BETWEEN {s1 + 1} AND {s2 + 1}"
        ).agg(F.count("*"))
        t0 = time.perf_counter()
        rows, read = scan_metrics.measure(df)
        lake_checks.append({"from": str(start), "to": str(stop - timedelta(days=1)), "stars": [s1 + 1, s2 + 1],
                            "spark": rows[0][0], "prefix": P.query(d1, d2, s1, s2),
                            "spark_ms": round((time.perf_counter() - t0) * 1000), **read})
    assert all(c["spark"] == c["prefix"] for c in lake_checks), "cube disagrees with the lake"

    return {
        "first_day": str(first), "days": int(A.shape[0]), "cells": int(A.size), "reviews": int(A.sum()),
        "queries_per_workload": config.RANGE_QUERIES, "min_true_count_scored": config.RANGE_MIN_TRUE,
        "work_per_query": _work_per_query(A, P, workloads["uniform_over_time"]),
        "lake_checks": lake_checks,
        "workloads": {name: _score_histograms(A, qs, np.array([P.query(*q) for q in qs], dtype=float))
                      for name, qs in workloads.items()},
    }
