"""Every path, table name and experiment constant, in one place.

Change a number here (a sample size, a sketch width) and every stage that uses it follows.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---- the dataset: Amazon Fine Foods reviews (Stanford SNAP), one text file -----------------------
DATA_URL = "https://snap.stanford.edu/data/finefoods.txt.gz"
RAW_FILE = ROOT / "data" / "finefoods.txt.gz"
# The published figures for this dataset. Ingest checks it reproduces them exactly.
EXPECTED = {"reviews": 568_454, "users": 256_059, "products": 74_258}

# ---- the lake: an Iceberg catalog called `lake`, stored as plain files under warehouse/ -----------
WAREHOUSE = ROOT / "warehouse"
ICEBERG_PACKAGE = "org.apache.iceberg:iceberg-spark-runtime-4.0_2.13:1.11.0"
BRONZE = "lake.bronze.reviews_raw"   # one row per review, every field still a string
SILVER = "lake.silver.reviews"       # typed, checked, partitioned by year
CUBE = "lake.gold.review_cube"       # the full data cube: all 8 groupings of (product, year, score)

RESULTS = ROOT / "results"           # one JSON per stage + charts + RESULTS.md

# ---- experiments -----------------------------------------------------------------------------------
SEED = 42
SAMPLE_FRACTIONS = [0.001, 0.01, 0.10]   # 0.1 %, 1 %, 10 % of the reviews
SAMPLE_RUNS = 1_000                      # repeats per sample size; 200 was too few (it once showed 90.5 % for a true ~95 %)
STRATUM_FLOOR = 100                      # stratified sampling: try to keep at least this many rows per year

HLL_P = 11                               # HyperLogLog: 2**11 = 2,048 one-byte registers
CMS_WIDTH, CMS_DEPTH = 2_000, 4          # Count-Min: 4 rows of 2,000 counters

HIST_BUCKETS = [24, 48, 96, 192, 384, 768]   # compressed range cube: buckets per score along the day axis
RANGE_QUERIES = 1_000                        # random range-count queries in the workload
RANGE_MIN_TRUE = 100                         # relative error is reported on queries matching >= 100 reviews
