"""Stage 5: distinct users and product frequencies from sketches built IN PARALLEL by Spark.

Each Spark task reads one partition of the silver table and builds its own HyperLogLog (distinct users)
and Count-Min (reviews per product). The driver merges the small sketches. The same happens per year,
so "distinct users in 2011 + 2012" is answered by merging two stored sketches, without a new scan.
"""
import time

from pyspark.sql import functions as F

from lakehouse import config
from lakehouse.sketches import CountMin, HyperLogLog


def _sketch_partition(rows):
    hll, cms = HyperLogLog(config.HLL_P), CountMin(config.CMS_WIDTH, config.CMS_DEPTH)
    for user_id, product_id in rows:
        hll.add(user_id)
        cms.add(product_id)
    yield hll, cms


def _merge(a, b):
    return a[0].merge(b[0]), a[1].merge(b[1])


def _add_user(hll, user_id):
    hll.add(user_id)
    return hll


def run(spark):
    df = spark.table(config.SILVER)
    exact_users = df.select(F.countDistinct("user_id")).first()[0]
    n = df.count()

    t0 = time.perf_counter()
    spark_hll = df.select(F.approx_count_distinct("user_id", 0.023)).first()[0]   # Spark's own HLL++
    spark_hll_s = time.perf_counter() - t0

    rdd = df.select("user_id", "product_id").rdd.map(tuple)
    t0 = time.perf_counter()
    hll, cms = rdd.mapPartitions(_sketch_partition).reduce(_merge)
    ours_s = time.perf_counter() - t0

    # Count-Min against the exact count of every product.
    exact = {r[0]: r[1] for r in df.groupBy("product_id").count().collect()}
    over = sorted((cms.estimate(p) - c, p) for p, c in exact.items())
    bound, prob = cms.guarantee(n)
    top = sorted(exact.items(), key=lambda kv: (-kv[1], kv[0]))[:10]

    # One HyperLogLog per year. aggregateByKey builds a per-year sketch inside every task and ships only
    # the sketches to be merged - the user ids themselves never cross the network.
    by_year = (df.select(F.year("review_ts").alias("y"), "user_id").rdd.map(tuple)
               .aggregateByKey(HyperLogLog(config.HLL_P), _add_user, HyperLogLog.merge).collectAsMap())
    merged = HyperLogLog(config.HLL_P).merge(by_year[2011]).merge(by_year[2012])
    exact_11_12 = df.where("review_ts >= '2011-01-01'").select(F.countDistinct("user_id")).first()[0]
    id_bytes = df.select("user_id").distinct().select(F.sum(F.length("user_id"))).first()[0]

    return {
        "rows": n,
        "distinct_users": {
            "exact": exact_users,
            "our_hll": round(hll.estimate()), "our_hll_error": round(hll.estimate() / exact_users - 1, 4),
            "spark_approx_count_distinct": spark_hll,
            "spark_error": round(spark_hll / exact_users - 1, 4),
            "hll_bytes": hll.size_bytes, "theory_std_error": round(1.04 / hll.m ** 0.5, 4),
            "exact_needs_at_least_bytes": id_bytes,   # just the id characters, before any set overhead
            "spark_partitions_merged": rdd.getNumPartitions(),
            "seconds": {"spark_hll": round(spark_hll_s, 2), "our_sketches_one_pass": round(ours_s, 2)},
        },
        "merge_by_year": {"years": [2011, 2012], "exact": exact_11_12, "merged_hll": round(merged.estimate()),
                          "error": round(merged.estimate() / exact_11_12 - 1, 4)},
        "count_min": {
            "width": cms.width, "depth": cms.depth, "bytes": cms.size_bytes, "products": len(exact),
            "never_under": over[0][0] >= 0,
            "mean_over_count": round(sum(o for o, _ in over) / len(over), 1),
            "max_over_count": over[-1][0],
            "bound": round(bound), "bound_probability": round(prob, 3),
            "share_within_bound": round(sum(o <= bound for o, _ in over) / len(over), 4),
            "top10": [{"product": p, "true": c, "estimate": cms.estimate(p)} for p, c in top],
            "single_review_products": {
                "count": sum(c == 1 for c in exact.values()),
                "mean_estimate": round(sum(cms.estimate(p) for p, c in exact.items() if c == 1)
                                       / max(1, sum(c == 1 for c in exact.values())), 1)},
        },
    }
