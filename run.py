"""Runs the pipeline. Each stage returns a dict of measurements, saved to results/<stage>.json.

    python run.py                 every stage, in order
    python run.py cube range      only these stages (the lake must already exist)
"""
import json
import sys
import time

from lakehouse import config
from pipeline import (s1_ingest, s2_quality, s3_cube, s4_sampling, s5_sketches, s6_range_queries,
                      s7_report)

STAGES = {
    "ingest": s1_ingest, "quality": s2_quality, "cube": s3_cube, "sampling": s4_sampling,
    "sketches": s5_sketches, "range": s6_range_queries, "report": s7_report,
}


def main(names):
    unknown = set(names) - set(STAGES)
    if unknown:
        sys.exit(f"unknown stage(s) {sorted(unknown)}; choose from {list(STAGES)}")
    config.RESULTS.mkdir(exist_ok=True)
    spark = None
    for name in names:
        stage = STAGES[name]
        if name != "report" and spark is None:     # the report only reads JSON, it needs no Spark
            from lakehouse.spark import get_spark
            spark = get_spark()
        print(f"\n=== {name} ===", flush=True)
        t0 = time.perf_counter()
        out = stage.run(spark)
        out["stage_seconds"] = round(time.perf_counter() - t0, 1)
        (config.RESULTS / f"{name}.json").write_text(json.dumps(out, indent=2, default=str))
        print(json.dumps(out, indent=2, default=str)[:1500], flush=True)
    if spark is not None:
        spark.stop()


if __name__ == "__main__":
    main(sys.argv[1:] or list(STAGES))
