"""Stage 3: the exact data cube, stored in the gold layer, and what it saves at query time.

GROUP BY CUBE(product, year, score) computes all 2^3 = 8 groupings ("cuboids") in one job:
(product, year, score), (product, year), ..., and the grand total (ALL). Each row stores n_reviews and
sum_score; the average is sum_score / n_reviews, so averages roll up correctly from any cuboid.
The gold table is partitioned by cuboid name, so a query on one cuboid reads only that cuboid's files.
"""
import time

from pyspark.sql import functions as F

from lakehouse import config, scan_metrics

DIMS = [("product_id", "product"), ("review_year", "year"), ("score", "score")]

CUBE_SQL = f"""
SELECT coalesce(nullif(concat_ws(',', {", ".join(
           f"IF(grouping({col}) = 0, '{name}', NULL)" for col, name in DIMS)}), ''), 'ALL') AS cuboid,
       product_id, review_year, score,
       count(*) AS n_reviews, sum(score) AS sum_score
FROM (SELECT product_id, year(review_ts) AS review_year, score FROM {config.SILVER})
GROUP BY CUBE(product_id, review_year, score)
"""

# The same three OLAP questions, answered from the base table and from the cube. No ORDER BY without a
# LIMIT: a global sort makes Spark scan its input twice (once to sample split points), which would double
# the "rows read" we report. Results are sorted in Python instead.
QUESTIONS = {
    "roll_up_avg_score_per_year": (
        f"SELECT year(review_ts) y, avg(score) a FROM {config.SILVER} GROUP BY 1",
        f"SELECT review_year y, sum_score / n_reviews a FROM {config.CUBE} WHERE cuboid = 'year'"),
    "dice_2012_reviews_per_score": (
        f"""SELECT score s, count(*) n FROM {config.SILVER}
            WHERE review_ts >= '2012-01-01' AND review_ts < '2013-01-01' GROUP BY 1""",
        f"""SELECT score s, n_reviews n FROM {config.CUBE}
            WHERE cuboid = 'year,score' AND review_year = 2012"""),
    "top10_products_by_reviews": (
        f"""SELECT product_id p, count(*) n FROM {config.SILVER}
            GROUP BY 1 ORDER BY n DESC, p LIMIT 10""",
        f"""SELECT product_id p, n_reviews n FROM {config.CUBE}
            WHERE cuboid = 'product' ORDER BY n DESC, p LIMIT 10"""),
}


def _timed(spark, sql):
    t0 = time.perf_counter()
    rows, read = scan_metrics.measure(spark.sql(sql))
    return rows, dict(read, ms=round((time.perf_counter() - t0) * 1000))


def run(spark):
    t0 = time.perf_counter()
    spark.sql(CUBE_SQL).writeTo(config.CUBE).partitionedBy(F.col("cuboid")).createOrReplace()
    build_s = round(time.perf_counter() - t0, 1)

    sizes = {r["cuboid"]: r["n"] for r in spark.sql(
        f"SELECT cuboid, count(*) n FROM {config.CUBE} GROUP BY cuboid ORDER BY n").collect()}
    base_rows = spark.table(config.SILVER).count()

    def table_bytes(t):
        return spark.sql(f"SELECT sum(file_size_in_bytes) FROM {t}.files").first()[0]

    questions = {}
    for name, (base_sql, cube_sql) in QUESTIONS.items():
        base_rows_out, from_base = _timed(spark, base_sql)
        cube_rows_out, from_cube = _timed(spark, cube_sql)
        if "LIMIT" not in base_sql:
            base_rows_out, cube_rows_out = sorted(base_rows_out), sorted(cube_rows_out)
        same = all(abs(float(a[1]) - float(b[1])) < 1e-9 and a[0] == b[0]
                   for a, b in zip(base_rows_out, cube_rows_out)) and len(base_rows_out) == len(cube_rows_out)
        questions[name] = {"same_answer": same, "from_base_table": from_base, "from_cube": from_cube,
                           "answer": [list(r) for r in cube_rows_out]}
    return {
        "build_seconds": build_s,
        "cuboid_rows": sizes,
        "cube_rows_total": sum(sizes.values()),
        "base_rows": base_rows,
        "cube_bytes": table_bytes(config.CUBE), "base_bytes": table_bytes(config.SILVER),
        "questions": questions,
    }
