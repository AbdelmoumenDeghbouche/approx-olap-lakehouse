"""Stage 4: answer from a SAMPLE, and say how wrong the answer may be.

Part A  AVG(score) from a 0.1 %, 1 % and 10 % random sample, with a 95 % confidence interval
        (mean +- 1.96 * s / sqrt(n)). Repeated 1,000 times: does the interval really contain the true
        answer about 95 % of the time?
Part B  AVG(score) GROUP BY year with a 1 % budget. A uniform sample misses the small years (1999 has
        6 reviews). A stratified sample gives every year a minimum share of the budget first.

Spark draws the sample once to show the real query path; the 1,000 repetitions run in NumPy on the
two columns involved (568k numbers fit in memory), because the statistics are the point, not the engine.
"""
import math

import numpy as np
from pyspark.sql import functions as F

from lakehouse import config

Z95 = 1.96


def _load(spark):   # sorted, so the same seed picks the same rows after every rebuild of the lake
    t = spark.sql(f"SELECT score, year(review_ts) AS year FROM {config.SILVER} ORDER BY score, year").toArrow()
    return t.column("score").to_numpy().astype(float), t.column("year").to_numpy()


def _uniform_runs(score, fraction, rng):
    truth, out = score.mean(), []
    for _ in range(config.SAMPLE_RUNS):
        s = score[rng.random(score.size) < fraction]        # keep each row with probability `fraction`
        half = Z95 * s.std(ddof=1) / math.sqrt(s.size)
        out.append((s.size, s.mean(), half, abs(s.mean() - truth) <= half))
    n, est, half, hit = map(np.array, zip(*out))
    return {"fraction": fraction, "avg_sample_rows": round(n.mean()),
            "mean_abs_error": round(float(np.abs(est - truth).mean()), 4),
            "max_abs_error": round(float(np.abs(est - truth).max()), 4),
            "avg_ci_half_width": round(float(half.mean()), 4),
            "ci_coverage": round(float(hit.mean()), 3)}


def _allocate(sizes, budget):
    """Stratified allocation: first min(size, floor) rows per year, then the rest of the budget
    in proportion to year size."""
    take = np.minimum(sizes, config.STRATUM_FLOOR)
    rest = budget - take.sum()
    extra = np.floor(rest * sizes / sizes.sum()).astype(int)
    return np.minimum(sizes, take + extra)


def _group_by_runs(score, year, budget, rng):
    years = np.unique(year)
    idx = {y: np.flatnonzero(year == y) for y in years}
    sizes = np.array([idx[y].size for y in years])
    truth = np.array([score[idx[y]].mean() for y in years])
    alloc = _allocate(sizes, budget)
    uni_err, str_err, uni_missing = [], [], []
    for _ in range(config.SAMPLE_RUNS):
        keep = rng.random(score.size) < budget / score.size        # uniform: same expected budget
        est = np.array([score[idx[y][keep[idx[y]]]].mean() if keep[idx[y]].any() else np.nan for y in years])
        uni_missing.append(int(np.isnan(est).sum()))
        uni_err.append(np.abs(est - truth) / truth)
        st = np.array([score[rng.choice(idx[y], n, replace=False)].mean() for y, n in zip(years, alloc)])
        str_err.append(np.abs(st - truth) / truth)
    uni_err, str_err = np.array(uni_err), np.array(str_err)
    return {
        "budget_rows": budget, "stratified_rows_used": int(alloc.sum()),
        "uniform_avg_years_missing": round(float(np.mean(uni_missing)), 2),
        "stratified_years_missing": 0,
        "per_year": [
            {"year": int(y), "reviews": int(n), "stratified_rows": int(a), "true_avg": round(float(t), 4),
             "uniform_mean_rel_error": None if np.isnan(u).all() else round(float(np.nanmean(u)), 4),
             "uniform_runs_missing": int(np.isnan(u).sum()),
             "stratified_mean_rel_error": round(float(s.mean()), 4)}
            for y, n, a, t, u, s in zip(years, sizes, alloc, truth, uni_err.T, str_err.T)],
    }


def run(spark):
    rng = np.random.default_rng(config.SEED)
    df = spark.table(config.SILVER)
    one = df.sample(fraction=0.01, seed=config.SEED).agg(
        F.count("*").alias("n"), F.avg("score").alias("avg"), F.stddev("score").alias("sd")).first()
    spark_sample = {"rows": one["n"], "estimate": round(one["avg"], 4),
                    "ci_half_width": round(Z95 * one["sd"] / math.sqrt(one["n"]), 4)}

    score, year = _load(spark)
    return {
        "true_avg_score": round(float(score.mean()), 4), "rows": int(score.size), "runs": config.SAMPLE_RUNS,
        "spark_one_percent_sample": spark_sample,
        "uniform": [_uniform_runs(score, f, rng) for f in config.SAMPLE_FRACTIONS],
        "group_by_year": _group_by_runs(score, year, round(0.01 * score.size), rng),
    }
