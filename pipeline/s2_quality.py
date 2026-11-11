"""Stage 2: data-quality checks on silver, one fix applied as an Iceberg UPDATE, and time travel to prove it.

Each check counts the rows that BREAK a rule. Severity says what happens:
  FAIL  the pipeline stops (data we cannot analyse safely)
  FIX   the bad values are repaired in place, and the old values stay readable in an older snapshot
  WARN  reported and kept, because fixing it is a business decision, not a technical one
"""
from lakehouse import config

S, B = config.SILVER, config.BRONZE
HELPFUL_BAD = f"SELECT count(*) FROM {S} WHERE helpful_yes > helpful_total"

CHECKS = [  # (name, severity, plain rule, SQL that counts the rows breaking it)
    ("keys_present", "FAIL", "every review has a product, a user, a score and a time",
     f"SELECT count(*) FROM {S} WHERE product_id = '' OR user_id = '' OR score IS NULL OR review_ts IS NULL"),
    ("score_1_to_5", "FAIL", "the star rating is a whole number from 1 to 5",
     f"SELECT count(*) FROM {S} WHERE score NOT BETWEEN 1 AND 5"),
    ("time_in_range", "FAIL", "the review date is inside the dataset's period (1999 to 2012)",
     f"SELECT count(*) FROM {S} WHERE review_ts < '1999-01-01' OR review_ts >= '2013-01-01'"),
    ("helpful_votes_consistent", "FIX", "helpful votes are never more than total votes",
     HELPFUL_BAD),
    ("one_review_per_user_product_day", "WARN",
     "a user reviews a product at most once per day (extra rows differ in text or votes, so they are kept)",
     f"SELECT count(*) - count(DISTINCT user_id, product_id, review_ts) FROM {S}"),
    ("not_cross_listed", "WARN",
     "a review text appears under one product only (Amazon shows one review on every size/flavour "
     "variant, so per-product counts include copies)",
     f"""SELECT count(*) - count(DISTINCT user_id, time, summary, text)
         FROM (SELECT DISTINCT * FROM {B})"""),
]

FIX_SQL = f"UPDATE {S} SET helpful_yes = NULL, helpful_total = NULL WHERE helpful_yes > helpful_total"


def _count(spark, sql, snapshot=None):
    if snapshot is not None:   # time travel: read the table as it was at that snapshot
        sql = sql.replace(f"FROM {S}", f"FROM {S} VERSION AS OF {snapshot}")
    return spark.sql(sql).first()[0]


def _latest_snapshot(spark, operation="%"):   # "append" = the snapshot that ingest wrote
    return spark.sql(f"""SELECT snapshot_id FROM {S}.snapshots WHERE operation LIKE '{operation}'
                         ORDER BY committed_at DESC LIMIT 1""").first()[0]


def run(spark):
    results, before = [], _latest_snapshot(spark, "append")   # the data exactly as ingest wrote it
    for name, severity, rule, sql in CHECKS:
        bad = _count(spark, sql, snapshot=before)   # same table however many times the stage runs
        results.append({"check": name, "severity": severity, "rule": rule, "bad_rows": bad,
                        "status": "PASS" if bad == 0 else severity})
    failed = [r["check"] for r in results if r["status"] == "FAIL"]
    if failed:
        raise RuntimeError(f"data-quality FAIL: {failed} - fix the source before analysing")

    # Repair only if the CURRENT data still has the problem; `before` stays the ingest snapshot.
    if _count(spark, HELPFUL_BAD):
        spark.sql(FIX_SQL)                      # Iceberg writes a NEW snapshot; the old one is untouched
    after = _latest_snapshot(spark)
    commit = spark.sql(f"SELECT operation, summary FROM {S}.snapshots WHERE snapshot_id = {after}").first()

    return {
        "checks": results,
        "fix": {
            "sql": FIX_SQL,
            "bad_rows_now": _count(spark, HELPFUL_BAD),
            "bad_rows_when_read_at_old_snapshot": _count(spark, HELPFUL_BAD, snapshot=before),
            "snapshot_before": before, "snapshot_after": after,
            "operation": commit["operation"],
            # copy-on-write: Iceberg rewrote only the files holding the 2 rows, not the whole table
            "data_files_rewritten": int(commit["summary"].get("deleted-data-files", 0)),
            "data_files_total": spark.sql(f"SELECT count(*) FROM {S}.files").first()[0],
        },
        "snapshots": [r.asDict() for r in spark.sql(
            f"SELECT snapshot_id, operation, committed_at FROM {S}.snapshots ORDER BY committed_at").collect()],
    }
