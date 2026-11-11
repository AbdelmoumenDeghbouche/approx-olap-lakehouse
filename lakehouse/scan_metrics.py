"""What did a query actually read? Iceberg counts it during the scan; this reads those counters back.

Used to PROVE partition pruning and cube savings with numbers (files read, bytes read, rows read)
instead of laptop timings, which are mostly Spark's fixed start-up cost at this data size.
"""

KEYS = {"resultDataFiles": "files_read", "skippedDataFiles": "files_skipped",
        "totalDataFileSize": "bytes_read", "numOutputRows": "rows_read"}


def measure(df):
    """Run `df` and return (rows, {files_read, files_skipped, bytes_read, rows_read}) of its table scan."""
    spark = df.sparkSession
    # Adaptive execution wraps the plan in a node that hides the scan, so switch it off for this query.
    old = spark.conf.get("spark.sql.adaptive.enabled")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    try:
        rows = df.collect()
        totals = dict.fromkeys(KEYS.values(), 0)
        leaves = df._jdf.queryExecution().executedPlan().collectLeaves().iterator()
        while leaves.hasNext():
            metrics = leaves.next().metrics()
            for iceberg_name, our_name in KEYS.items():
                if metrics.contains(iceberg_name):
                    totals[our_name] += int(metrics.get(iceberg_name).get().value())
        return rows, totals
    finally:
        spark.conf.set("spark.sql.adaptive.enabled", old)
