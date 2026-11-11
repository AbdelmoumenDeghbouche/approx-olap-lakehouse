# Approximate OLAP on a Lakehouse

A small but complete cloud-style data platform, built on Apache Spark and Apache Iceberg. Raw reviews land in a
lake, get checked and cleaned, and become an OLAP data cube. Then the cube is answered **approximately** three
ways: from samples, from sketches, and from a compressed cube. For each one, the project measures what you give
up in accuracy for what you save in storage.

Data: 568,454 Amazon Fine Foods reviews (Stanford SNAP). By Abdelmoumen Deghbouche.

![Range-query error against storage, for two query workloads](results/charts/range_tradeoff.png)

## The finding

**The best way to compress a data cube depends on the queries it will be asked, not only on the data.**

The project compresses a (day × score) review-count cube from 23,840 cells down to 0.6–19% of that size. It
uses two classic bucketings: equal-width (every bucket spans the same number of days) and equal-count (every
bucket holds the same number of reviews). It then answers two workloads of 1,000 random range queries each.

| 192 buckets = 4.8% of the cube | median error, queries spread evenly over time | median error, queries follow the data |
|---|---|---|
| equal-width buckets | **0.55%** | 0.77% |
| equal-count buckets | 1.32% | **0.38%** |

The winner flips. Equal-count buckets are narrow where reviews are dense, so they win when the queries go where
the data is. They are very wide in the quiet early years (1999–2006 holds about 1.6% of all reviews), so they
lose when queries are spread evenly over time. Full tables: [`results/RESULTS.md`](results/RESULTS.md).

## Architecture

```
 SNAP  finefoods.txt.gz (122 MB, text)
   |   s1 ingest: one Spark job; "\n\n" is the record separator, a regex per field
   v
 BRONZE  lake.bronze.reviews_raw        every field as text, exactly as it arrived
   |   drop 281 exact copies, cast types
   v
 SILVER  lake.silver.reviews            6 typed columns, partitioned by years(review_ts)
   |   s2 quality: 6 checks (FAIL / FIX / WARN), the fix is an Iceberg UPDATE -> new snapshot
   |
   +--> s3  GOLD lake.gold.review_cube  GROUP BY CUBE: all 8 groupings, partitioned by cuboid
   +--> s4  samples   uniform vs stratified, with 95% confidence intervals
   +--> s5  sketches  HyperLogLog + Count-Min built per Spark task, merged on the driver
   +--> s6  range cube  prefix sums (exact, 4 reads) vs bucket histograms (approximate, small)
                 |
                 v
         s7 report: results/*.json -> charts + RESULTS.md
```

Every table is an Iceberg table in a catalog named `lake`, stored as Parquet files under `warehouse/`. Iceberg
adds the parts a plain folder of Parquet files lacks: snapshots, time travel, row-level UPDATE and DELETE,
hidden partitioning, and per-file statistics. The project uses each of these and measures it.

## What each stage proves

| stage | what it shows | measured |
|---|---|---|
| `s1_ingest` | raw → bronze → silver; hidden partitioning prunes files | a 2012-only query reads **1 of 14** files (198,601 of 568,173 rows) |
| `s2_quality` | checks with a severity; repair without losing history | 2 rows with more helpful than total votes, fixed by rewriting **1 of 14** files; time travel still shows them. 173,042 reviews (30%) are cross-listed copies |
| `s3_cube` | the full cube, and what it saves | the cube (586,453 rows) is **bigger than the data**; AVG per year reads 1,868 bytes instead of 6,737,036, with the same answer |
| `s4_sampling` | answers from samples, with an honest error bar | 1% sample: error 0.014 stars, interval right in 94.7% of 1,000 runs; uniform sampling loses 3.3 of 14 years, stratified loses none |
| `s5_sketches` | distinct counts and frequencies in kilobytes | 2,048-byte HyperLogLog: 261,232 vs 256,059 users (+2.0%, theory ±2.3%); Count-Min never under-counts |
| `s6_range_queries` | exact vs compressed range-sum cube | prefix sums: 4 cells per query instead of 1,274 on average; see the finding above |

Every exact answer is cross-checked: the cube against the base table, and prefix sums against brute-force
scanning and against Spark querying the lake.

## Run it

Requirements: Python 3.10+ and Java 21 (what this was tested with), plus internet on the first run (the dataset
and the Iceberg jar are downloaded).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
.venv/Scripts/python run.py                                    # every stage, about 2 minutes on a laptop
.venv/Scripts/python run.py cube range report                  # only some stages
.venv/Scripts/python -m pytest -q                              # tests for the sketches and the range cube
```

On Windows, Spark needs two Hadoop helper files (`winutils.exe`, `hadoop.dll`). `lakehouse/spark.py` downloads
them once from the community build at github.com/cdarlint/winutils and refuses them if their SHA-256 has changed.

## Layout

```
run.py                     runs the stages, saves results/<stage>.json
lakehouse/                 reusable pieces, no experiment logic
  config.py                every path, table name and experiment constant
  spark.py                 the SparkSession + Iceberg catalog `lake`
  scan_metrics.py          reads Iceberg's scan counters (files / bytes / rows actually read)
  sketches.py              HyperLogLog and Count-Min, mergeable
  range_cube.py            prefix-sum cube, bucket histogram, equal-width / equal-count bucketing
pipeline/                  one file per stage, s1 ... s7
tests/                     the promises of sketches.py and range_cube.py
results/                   JSON per stage, charts/, RESULTS.md
```

## Moving it to the cloud

Nothing in the stages names a machine. To run on a cluster with S3, three settings in `lakehouse/spark.py`
change: the master (a cluster instead of `local[*]`), the catalog (AWS Glue or an Iceberg REST catalog instead
of `hadoop`), and the warehouse (`s3://bucket/warehouse` instead of a local folder), plus the AWS jars. This
repository has only been run locally. The cloud version is a design, not a measured result.

## Limits, stated plainly

- 568k rows is small for Spark. Most of each query's time is Spark's fixed start-up cost, so this project
  compares the **work** done (files, bytes, rows, cells read), not laptop milliseconds.
- The raw file is gzip, which cannot be split, so bronze is written by a single task.
- The histograms assume reviews are spread evenly inside a bucket, and short queries suffer most from that:
  at 192 buckets, queries of up to one week have a median error of 7–12% (depending on bucketing and
  workload), while for queries longer than a year it is under 1%.
- Sampling is repeated in NumPy on two columns that fit in memory. Spark draws one real sample to show the
  query path.

## References

- J. Gray, S. Chaudhuri, A. Bosworth, A. Layman, D. Reichart, M. Venkatrao, F. Pellow, H. Pirahesh. *Data Cube:
  A Relational Aggregation Operator Generalizing Group-By, Cross-Tab, and Sub-Totals.* Data Mining and Knowledge
  Discovery 1(1), 1997.
- C.-T. Ho, R. Agrawal, N. Megiddo, R. Srikant. *Range Queries in OLAP Data Cubes.* SIGMOD 1997.
- S. Acharya, P. B. Gibbons, V. Poosala. *Congressional Samples for Approximate Answering of Group-By Queries.*
  SIGMOD 2000.
- P. Flajolet, É. Fusy, O. Gandouet, F. Meunier. *HyperLogLog: the analysis of a near-optimal cardinality
  estimation algorithm.* AofA 2007.
- G. Cormode, S. Muthukrishnan. *An improved data stream summary: the count-min sketch and its applications.*
  Journal of Algorithms 55(1), 2005.
- Dataset: J. McAuley, J. Leskovec. *From amateurs to connoisseurs: modeling the evolution of user expertise
  through online reviews.* WWW 2013. https://snap.stanford.edu/data/web-FineFoods.html
