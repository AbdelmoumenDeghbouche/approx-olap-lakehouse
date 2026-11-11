"""Stage 1: raw text file -> bronze table -> silver table.

bronze  keeps every review exactly as it arrived (all 8 fields, as strings). If a later stage has a bug,
        we rebuild from bronze without downloading again.
silver  drops exact copies (rows identical in all 8 fields), then keeps the 6 fields the analysis needs,
        with real types, partitioned by year. Iceberg's
        `years(review_ts)` is "hidden partitioning": queries filter on review_ts and Iceberg skips the
        years they do not need, without the query ever naming a partition column.
"""
import time
import urllib.request

from pyspark.sql import functions as F

from lakehouse import config, scan_metrics

FIELDS = {  # column name -> the label that starts its line in the raw file
    "product_id": "product/productId", "user_id": "review/userId", "profile_name": "review/profileName",
    "helpfulness": "review/helpfulness", "score": "review/score", "time": "review/time",
    "summary": "review/summary", "text": "review/text",
}


def _download():
    if not config.RAW_FILE.exists():
        config.RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {config.DATA_URL} (122 MB) ...", flush=True)
        urllib.request.urlretrieve(config.DATA_URL, config.RAW_FILE)


def run(spark):
    _download()
    t0 = time.perf_counter()

    # Reviews are separated by a blank line, so "\n\n" is the record separator: one Spark row = one review.
    raw = spark.read.option("lineSep", "\n\n").text(str(config.RAW_FILE))
    bronze = raw.select(*[
        F.regexp_extract("value", rf"(?m)^{label}: (.*)$", 1).alias(col) for col, label in FIELDS.items()
    ]).where(F.col("product_id") != "")      # the file ends with a blank line -> one empty record
    bronze.writeTo(config.BRONZE).using("iceberg").createOrReplace()
    t_bronze = time.perf_counter() - t0

    b = spark.table(config.BRONZE)
    counts = b.agg(F.count("*").alias("reviews"), F.countDistinct("user_id").alias("users"),
                   F.countDistinct("product_id").alias("products")).first().asDict()
    for k, v in config.EXPECTED.items():   # a wrong record separator or regex would shift these
        assert counts[k] == v, f"{k}: got {counts[k]:,}, expected {v:,} - the parse is wrong"

    spark.sql(f"""
        CREATE OR REPLACE TABLE {config.SILVER} (
            product_id string, user_id string, helpful_yes int, helpful_total int,
            score int, review_ts timestamp)
        USING iceberg PARTITIONED BY (years(review_ts))""")
    votes = F.split("helpfulness", "/")      # "3/5" -> 3 of 5 voters found the review helpful
    silver = b.dropDuplicates().select(
        "product_id", "user_id",
        votes[0].cast("int").alias("helpful_yes"), votes[1].cast("int").alias("helpful_total"),
        F.col("score").cast("double").cast("int").alias("score"),        # "5.0" -> 5
        F.timestamp_seconds(F.col("time").cast("long")).alias("review_ts"),
    )
    silver.writeTo(config.SILVER).append()
    t_total = time.perf_counter() - t0

    s = spark.table(config.SILVER)
    silver_rows = s.count()

    def table_bytes(table):
        return spark.sql(f"SELECT sum(file_size_in_bytes) b, count(*) n FROM {table}.files").first()

    parts = spark.sql(f"""SELECT partition.review_ts_year + 1970 AS year, record_count, file_count
                          FROM {config.SILVER}.partitions ORDER BY year""").collect()
    # Partition pruning, measured: the same average with and without a "2012 only" filter.
    _, read_all = scan_metrics.measure(s.agg(F.avg("score")))
    _, read_2012 = scan_metrics.measure(s.where("review_ts >= '2012-01-01'").agg(F.avg("score")))
    bb, sb = table_bytes(config.BRONZE), table_bytes(config.SILVER)
    return {
        "bronze_counts": counts,
        "silver_rows": silver_rows,
        "exact_copies_dropped": counts["reviews"] - silver_rows,
        "raw_file_bytes": config.RAW_FILE.stat().st_size,
        "bronze": {"bytes": bb["b"], "files": bb["n"]},
        "silver": {"bytes": sb["b"], "files": sb["n"]},
        "partitions": [p.asDict() for p in parts],
        "pruning": {"avg_score_all_years": read_all, "avg_score_2012_only": read_2012},
        "seconds": {"bronze": round(t_bronze, 1), "bronze_and_silver": round(t_total, 1)},
    }
